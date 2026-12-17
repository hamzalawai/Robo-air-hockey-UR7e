"""Offensive play for an observed puck, including a run-up and a clear return home."""

from collections import deque
from dataclasses import dataclass, replace
import math

from prediction.intercept import Mode, Target
from prediction.offense import Opportunity, Stroke, profile, stationary_return_speed, through_contact
from prediction.puck_physics import State, coast_time, propagate
from ur7e.strike_motion import follow_through_distance


@dataclass(frozen=True)
class Play:
    target: Target
    action: str
    deadline_ns: int = 0
    stroke: Stroke | None = None

    @classmethod
    def contact(cls, stroke, forecast, max_std):
        mode = Mode.BLOCK if stroke.redirect else Mode.STRIKE
        if stroke.on_ready:
            mode = Mode.DRIVE
        target = Target(mode, stroke.x, stroke.y, stroke.vx, stroke.vy,
                        not stroke.preparing, 1 / (1 + forecast.std / max_std))
        action = 'stage' if stroke.preparing else ('redirect' if stroke.redirect else 'swing')
        return cls(target, action, forecast.deadline_ns, stroke)


@dataclass(frozen=True)
class FlightFit:
    state: State
    noise: float
    mean_time: float
    time_spread: float
    count: int
    parked: bool

    def error(self, dt):
        if self.parked:
            return self.noise
        return self.noise * math.sqrt(1 + 1/self.count + (dt - self.mean_time)**2 / self.time_spread)


class ObservedFlight:
    """Fit a short uninterrupted sequence of actual sightings in coast-time coordinates."""

    def __init__(self):
        self.samples = deque(maxlen=9)

    def add(self, stamp, state, position_std, drag, tolerance):
        samples = self.samples
        if samples and not 0 < stamp - samples[-1][0] <= 90_000_000:
            samples.clear()
        samples.append((stamp, state.x, state.y, position_std))
        while stamp - samples[0][0] > 250_000_000:
            samples.popleft()
        if len(samples) < 3 or stamp - samples[0][0] < 55_000_000:
            return None
        times = [coast_time((t - stamp)*1e-9, drag) for t, *_ in samples]
        count = len(times)
        mean_t = sum(times) / count
        spread = sum((t - mean_t)**2 for t in times)
        mx, my = (sum(s[i] for s in samples)/count for i in (1, 2))
        vx, vy = (sum((t-mean_t)*(s[i]-mean) for t, s in zip(times, samples))/spread
                  for i, mean in ((1, mx), (2, my)))
        x, y = mx - vx*mean_t, my - vy*mean_t
        residual = max(math.hypot(s[1]-x-vx*t, s[2]-y-vy*t) for t, s in zip(times, samples))
        noise = max(.001, residual, max(s[3] for s in samples))
        if (noise > tolerance or math.hypot(vx-state.vx, vy-state.vy) >
                max(.06, .20 * math.hypot(vx, vy))):
            return None
        parked = (math.hypot(vx, vy) * -times[0] <= 2*noise and
                  max(math.hypot(s[1]-mx, s[2]-my) for s in samples) <= 2*noise and
                  math.hypot(state.vx, state.vy) < .045)
        estimate = State(mx, my, 0., 0.) if parked else State(x, y, vx, vy)
        return FlightFit(estimate, noise, mean_t, spread, count, parked)


def clears_puck(start, end, puck, clearance):
    """A straight reposition may separate from a touching puck."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    rx, ry = start[0] - puck[0], start[1] - puck[1]
    distance2 = dx*dx + dy*dy
    if distance2 == 0 or rx*dx + ry*dy >= 0:
        return True
    t = min(1., -(rx*dx + ry*dy)/distance2)
    return math.hypot(rx+t*dx, ry+t*dy) >= clearance


class OffensivePlay:
    def __init__(self, returns, slow_speed=.14, horizon=2.5, retry_delay=1.):
        if not all(0 < v < math.inf for v in (slow_speed, horizon, retry_delay)):
            raise ValueError('offensive speed, horizon and retry delay must be positive and finite')
        self.returns = returns
        self.p = returns.p
        self.slow_speed = slow_speed
        self.horizon = horizon
        self.retry_delay_ns = round(retry_delay*1e9)
        self.track = ObservedFlight()
        self.reset()

    def reset(self):
        self.returns.reset()
        self.track.samples.clear()
        self.drive = None
        self.windup = None
        self.obstacle = None
        self.speed_factor = 1.
        self.sent_deadlines = deque(maxlen=256)
        self.retry_at_ns = 0

    def sent(self, deadline_ns):
        if not self.sent_deadlines or self.sent_deadlines[-1] != deadline_ns:
            self.sent_deadlines.append(deadline_ns)

    def completed(self, deadline_ns, now_ns):
        if deadline_ns in self.sent_deadlines:
            self.reset()
            self.retry_at_ns = now_ns + self.retry_delay_ns

    def recover(self):
        self.returns.abandon(interrupted=True)
        self.track.samples.clear()
        self.drive = None
        self.windup = None

    def reject(self, deadline_ns):
        if self.drive and self.drive.puck.deadline_ns == deadline_ns:
            self.speed_factor = max(.8, .9 * self.speed_factor)
            self.drive = None
            self.track.samples.clear()
        else:
            self.returns.reject(deadline_ns)

    @property
    def clearance(self):
        return self.p.paddle_radius + self.p.puck_radius + self.p.hysteresis

    def waypoint(self, paddle, destination, puck):
        """Choose the next in-box leg, passing to one side if the puck blocks the chord."""
        if puck is None or clears_puck(paddle, destination, puck, self.clearance):
            return destination
        if math.dist(paddle, puck) < self.clearance:
            # A missed shot can leave the striker touching the puck. First
            # separate sideways, then use the ordinary route behind it.
            gap = self.clearance + .010
            sides = [(paddle[0], puck[1] + sign*gap) for sign in (-1, 1)]
            sides = [pt for pt in sides if self.returns.inside(*pt)
                     and clears_puck(paddle, pt, puck, self.clearance)]
            if sides:
                return min(sides, key=lambda pt: math.dist(paddle, pt) + math.dist(pt, destination))
        best_length, best = math.inf, paddle
        for sign in (-1, 1):
            y = puck[1] + sign * (self.clearance + .010)
            route = [paddle, (paddle[0], y), (destination[0], y), destination]
            if not all(self.returns.inside(*point) for point in route):
                continue
            legs = list(zip(route, route[1:]))
            if not all(clears_puck(a, b, puck, self.clearance) for a, b in legs):
                continue
            length = sum(math.dist(a, b) for a, b in legs)
            if length < best_length:
                best_length = length
                best = next((pt for pt in route[1:] if math.dist(paddle, pt) > .006), destination)
        return best

    def home(self, paddle):
        goal = self.returns.home
        puck = self.obstacle
        if puck is not None and math.dist(goal, puck) < self.clearance:
            # The puck can occupy the ready spot. Settle just behind or beside it.
            gap = self.clearance + .010
            choices = ((puck[0]-gap, goal[1]), (goal[0], puck[1]-gap), (goal[0], puck[1]+gap))
            reachable = [pt for pt in choices if self.returns.inside(*pt) and math.dist(pt, puck) >= self.clearance]
            goal = min(reachable, key=lambda pt: math.dist(pt, paddle)) if reachable else paddle
        return Play(Target(Mode.HOME, *self.waypoint(paddle, goal, puck), committed=True), 'recover')

    def return_home(self, paddle, scale):
        self.recover()
        if 0 < scale <= 1 and self.returns.inside(*paddle):
            return self.home(paddle)
        return Play(Target(Mode.HOLD), 'hold')

    def projected_contact(self, fit, observation_ns, deadline_ns, table):
        p = self.p
        dt = (deadline_ns - observation_ns) * 1e-9
        std = fit.error(dt)
        if dt <= 0 or std > p.max_commit_std:
            return None
        result = propagate(fit.state, dt, table)
        if result is None or result[1]:
            return None
        s = result[0]
        if not -p.length/2 + p.puck_radius <= s.x < 0:
            return None
        return Opportunity(s.x, s.y, s.vx, s.vy, std, deadline_ns, result[1])

    def powered_stroke(self, o, paddle, scale, table, direct):
        """Choose a goalward contact, then run through it at the available speed."""
        r, p = self.returns, self.p
        gap = p.puck_radius + p.paddle_radius
        follow = p.strike_travel
        vmax, accel = r.move_speed*scale, r.acceleration*scale**2
        cap = min(vmax, p.strike_max_speed*scale) * self.speed_factor
        mouth = p.goal_width/2 - p.puck_radius
        for bank, aim_y, ux, uy, _, _ in r.lanes(o, mouth, table):
            # The normal points along the desired change in puck momentum.
            out = stationary_return_speed(o.vx, o.vy, ux, uy, p.impact_restitution) + (1+p.impact_restitution)*cap
            ix, iy = out*ux-o.vx, out*uy-o.vy
            impulse = math.hypot(ix, iy)
            if ix <= 0 or impulse <= 0:
                continue
            nx, ny = ix/impulse, iy/impulse
            x, y = o.x-gap*nx, o.y-gap*ny
            if not r.inside(x, y):
                continue
            start = paddle
            if not direct:
                runup = next((d for d in (2*follow, follow, follow/2)
                              if r.inside(x-d*nx, y-d*ny)), 0.)
                start = (x-runup*nx, y-runup*ny)
            dx, dy = x-start[0], y-start[1]
            runup = math.hypot(dx, dy)
            if dx <= 0 or runup < .4*follow:
                continue
            fx, fy = dx/runup, dy/runup
            alignment = fx*nx + fy*ny
            travel = follow_through_distance((x, y), (fx, fy), runup, follow, r.inside)
            end = (x+travel*fx, y+travel*fy)
            if alignment < .65 or not r.inside(*end):
                continue
            hit_time, peak = through_contact(runup, travel, vmax, accel)
            if r.travel_times is not None:
                checked = r.travel_times.estimate(start, end, scale, dispatch=0.)
                if checked is not None:
                    stretch = max(1., checked/profile(runup+travel, vmax, accel)[0])
                    hit_time *= stretch
                    peak /= stretch
            speed = min(cap, peak)
            kick = (1+p.impact_restitution)*(speed*alignment-o.vx*nx-o.vy*ny)
            if speed < .65*cap or kick <= 0 or o.vx+kick*nx <= table.drag*(r.goal_x-o.x):
                continue
            shot = Stroke(o, x, y, speed*fx, speed*fy, bank, aim_y, direct)
            return shot, start, hit_time*peak/speed
        return None

    def approach(self, state, fit, now_ns, paddle, scale, table, position_std):
        """Move behind the seen puck without waiting for a long-range impact forecast."""
        if fit is None:
            state = State(state.x, state.y, 0., 0.)
        else:
            # Lead a drifting puck by at most one backswing during positioning.
            speed = math.hypot(fit.state.vx, fit.state.vy)
            ahead = min(self.p.strike_lead, self.p.strike_travel/max(speed, .001))
            projected = propagate(fit.state, ahead, table)
            if projected and not projected[1] and projected[0].x < 0:
                state = projected[0]
        o = Opportunity(state.x, state.y, state.vx, state.vy, position_std, now_ns)
        motion = self.powered_stroke(o, paddle, scale, table, direct=False)
        if motion is None:
            self.windup = None
            return None
        _, stage, _ = motion
        if (self.windup is None or math.dist(self.windup, stage) > self.p.paddle_radius or
                math.dist(self.windup, self.obstacle) < self.clearance):
            self.windup = stage
        waypoint = self.waypoint(paddle, self.windup, self.obstacle)
        if waypoint == paddle and math.dist(waypoint, self.windup) > self.p.commit_tolerance:
            self.windup = None
            return self.home(paddle)
        return Play(Target(Mode.HOME, *waypoint, committed=True), 'windup')

    def possession(self, state, fit, observed_ns, now_ns, paddle, scale, arm_eta, table):
        r = self.returns
        if self.drive is not None:
            stroke = self.drive
            o = stroke.puck
            if now_ns < o.deadline_ns:
                if stroke.on_ready:
                    error = max(math.hypot(state.x - o.x, state.y - o.y),
                                .10 * math.hypot(state.vx, state.vy))
                else:
                    # Compare the revised impact in metres, including velocity
                    # drift over the remaining flight.
                    estimate = fit.state if fit else state
                    coast = coast_time((o.deadline_ns - observed_ns)*1e-9, table.drag)
                    error = math.hypot(estimate.x + estimate.vx*coast - o.x,
                                       estimate.y + estimate.vy*coast - o.y)
                if (error < self.p.paddle_radius and
                        math.hypot(stroke.vx, stroke.vy) <= self.p.strike_max_speed*scale + 1e-8):
                    return Play.contact(stroke, o, self.p.max_commit_std)
            self.drive = None
            return None

        if fit is None:
            return None
        if fit.parked:
            # Only a latest-contact bound is needed. The arm can dispatch now.
            leads = (self.horizon,)
        else:
            lead = arm_eta + max(self.p.strike_lead, 2*r.margin)
            leads = (lead + .04*step for step in range(1 + math.floor((self.horizon-lead)/.04)))
        for remaining in leads:
            deadline = now_ns + round(remaining * 1e9)
            o = self.projected_contact(fit, observed_ns, deadline, table)
            if o is None:
                continue
            budget = remaining-arm_eta-2*r.margin
            direct = self.powered_stroke(o, paddle, scale, table, direct=True)
            if direct and direct[2] <= budget:
                direct_speed = math.hypot(direct[0].vx, direct[0].vy)
                if fit.parked and direct_speed < .9*self.p.strike_max_speed*scale:
                    staged = self.powered_stroke(o, paddle, scale, table, direct=False)
                    if staged and math.hypot(staged[0].vx, staged[0].vy) > 1.12*direct_speed:
                        return None  # Complete the local backswing for a stronger hit.
                self.drive = replace(direct[0], on_ready=fit.parked)
                self.windup = None
                return Play.contact(self.drive, o, self.p.max_commit_std)
        return None

    def moving_contacts(self, contacts, fit, observed_ns, now_ns, table):
        """Use the observed straight flight at each advertised intercept depth."""
        if fit is None or fit.state.vx >= -self.slow_speed:
            return contacts
        s = fit.state
        refined = []
        for o in contacts:
            coast = (o.x-s.x)/s.vx
            decay = 1 - table.drag*coast
            if o.bounces == 0 and coast > 0 and decay > 0:
                elapsed = -math.log1p(-table.drag*coast)/table.drag if table.drag else coast
                y = s.y + s.vy*coast
                std = fit.error(coast)*math.hypot(1., s.vy/s.vx)
                deadline = observed_ns + round(elapsed*1e9)
                # Both estimates must describe the same pass and exclude a rail.
                if (now_ns < deadline and abs(deadline-o.deadline_ns)*1e-9 <= .025 + .2*elapsed and
                        abs(y)+2*std < table.side_wall and std < o.std and
                        abs(y-o.y) <= max(self.p.commit_tolerance, 2*o.std)):
                    o = replace(o, y=y, vx=s.vx*decay, vy=s.vy*decay, std=std, deadline_ns=deadline)
            refined.append(o)
        return refined

    def close_puck_play(self, state, observed_ns, now_ns, position_std, paddle, scale, table, incoming):
        return None

    def update(self, contacts, *, state, observed_ns, now_ns, position_std, paddle, scale,
               arm_eta, table, incoming, travel_times=None):
        r = self.returns
        r.travel_times = travel_times
        if not (0 < scale <= 1 and r.acceleration*scale**2 > 0 and
                math.isfinite(arm_eta) and arm_eta >= 0 and r.inside(*paddle)):
            self.recover()
            return Play(Target(Mode.HOLD), 'hold')
        if state is None:
            return self.return_home(paddle, scale)
        fit = self.track.add(observed_ns, state, position_std, table.drag, self.p.commit_tolerance)
        # A position move can finish through modest velocity-estimate noise.
        # A newly confirmed fast incoming pass still goes directly to defense/return.
        limit = self.slow_speed * (1.35 if self.windup is not None or self.drive is not None else 1.)
        slow = math.hypot(state.vx, state.vy) <= limit and state.x < 0
        behind = state.x < paddle[0] - self.p.hysteresis
        self.obstacle = (state.x, state.y) if slow or behind else None
        if slow and min(table.side_wall - abs(state.y),
                        table.length/2 - self.p.puck_radius - abs(state.x)) <= self.p.hysteresis:
            self.recover()
            return self.home(paddle)
        choice = self.close_puck_play(state, observed_ns, now_ns, position_std, paddle, scale, table, incoming)
        if choice is not None:
            return choice
        if min(observed_ns, now_ns) < self.retry_at_ns:
            if incoming:
                return None  # Keep blocking incoming shots during the recovery interval.
            if slow and position_std <= self.p.max_commit_std:
                return self.approach(state, fit, now_ns, paddle, scale, table, position_std) or self.home(paddle)
            return self.home(paddle)
        # With a visible puck, first try a stroke from the actual paddle pose.
        # If the puck is behind us, waypoint() routes a local backswing around it.
        has_approach = (fit is not None and not behind and (state.x < 0 or incoming)
                        and r.active is None and not r.spent)
        if ((slow or self.drive is not None or has_approach)
                and position_std <= self.p.max_commit_std):
            choice = self.possession(state, fit, observed_ns, now_ns, paddle, scale, arm_eta, table)
            if choice is not None:
                r.reset()
                return choice
        if slow:
            r.reset()
            if position_std <= self.p.max_commit_std:
                setup = self.approach(state, fit, now_ns, paddle, scale, table, position_std)
                if setup is not None:
                    return setup
            self.drive = None
            return None if incoming and not behind else self.home(paddle)
        self.drive = self.windup = None
        self.speed_factor = 1.
        if behind:
            r.abandon()
            return self.home(paddle)
        contacts = self.moving_contacts(contacts, fit, observed_ns, now_ns, table)
        choice = r.update(contacts, valid=True, incoming=incoming, now_ns=now_ns, paddle=paddle,
                          scale=scale, arm_eta=arm_eta, table=table, travel_times=travel_times)
        return Play.contact(*choice, self.p.max_commit_std) if choice else None


class DelayedOffensivePlay(OffensivePlay):
    """Wait on a close puck, then finish one local backswing before striking."""

    def update(self, contacts, **observations):
        play = super().update(contacts, **observations)
        # Close-puck setups already have a watch period. Other backswings
        # frequently turn into direct shots within the first few sightings.
        if play is None or play.action != 'windup' or self.stage is not None:
            self.last_windup_ns = None
            return play
        stamp = observations['observed_ns']
        if self.last_windup_ns is None or not 0 < stamp - self.last_windup_ns <= 160_000_000:
            self.windup_since_ns = stamp
        self.last_windup_ns = stamp
        if stamp - self.windup_since_ns < 160_000_000:
            return Play(Target(Mode.HOLD), 'watch')
        return play

    def recover(self):
        super().recover()
        self.clear_close_setup()
        self.last_windup_ns = None

    def reset(self):
        super().reset()
        self.clear_close_setup()
        self.last_windup_ns = None

    def clear_close_setup(self):
        self.close_since_ns = None
        self.setup_puck = self.stage = self.leg = None

    def close_puck_play(self, state, observed_ns, now_ns, position_std, paddle, scale, table, incoming):
        close = self.clearance + self.p.strike_travel
        slow = state.x < 0 and math.hypot(state.vx, state.vy) <= self.slow_speed
        puck = (state.x, state.y)
        near = math.dist(paddle, puck) <= close + (self.p.hysteresis if self.close_since_ns is not None else 0.)
        eligible = slow and position_std <= self.p.max_commit_std and self.drive is None and self.returns.active is None
        if self.setup_puck and math.dist(self.setup_puck, puck) > self.p.paddle_radius:
            self.clear_close_setup()
        if eligible and near:
            if self.close_since_ns is None:
                self.close_since_ns = observed_ns
        elif not eligible or self.stage is None:
            self.clear_close_setup()

        if min(observed_ns, now_ns) < self.retry_at_ns:
            # Let ordinary cooldown handling route an incoming fast puck to defense.
            if incoming and not slow:
                return None
            return Play(Target(Mode.HOLD), 'watch')
        if self.close_since_ns is None:
            return None
        if observed_ns - self.close_since_ns < 350_000_000:
            return Play(Target(Mode.HOLD), 'watch')

        if self.stage is None:
            o = Opportunity(*puck, state.vx, state.vy, position_std, now_ns)
            motion = self.powered_stroke(o, paddle, scale, table, direct=False)
            if motion is None:
                return self.return_home(paddle, scale)
            self.stage, self.setup_puck = motion[1], puck
        if math.dist(paddle, self.stage) <= .006:
            return None  # Ordinary offense can now commit from the measured backswing pose.
        if (self.leg is None or math.dist(paddle, self.leg) <= .006 or
                not clears_puck(paddle, self.leg, puck, self.clearance)):
            self.leg = self.waypoint(paddle, self.stage, puck)
        self.windup = self.stage
        return Play(Target(Mode.HOME, *self.leg, committed=True), 'windup')
