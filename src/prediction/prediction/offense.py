"""One-touch air-hockey returns from timestamped puck crossing forecasts (SI units)."""

from collections import deque
from dataclasses import dataclass, replace
import math
from statistics import median

from ur7e.strike_motion import follow_through_distance


def contact_lines(ready_x, gap, travel):
    """Five additional puck planes, including a stroke from the centered ready pose."""
    staged = ready_x + gap + travel
    return tuple(sorted({x for x in (ready_x + gap + 0.16 * travel, staged, staged + travel,
                                     staged * 0.6, staged * 0.3) if ready_x < x < 0}))


def stationary_return_speed(vx, vy, ux, uy, restitution):
    """Positive root of the disk impact equation for a stationary paddle."""
    b = (1 - restitution) * (vx*ux + vy*uy)
    return (b + math.sqrt(b*b + 4*restitution*(vx*vx + vy*vy))) / 2


@dataclass(frozen=True)
class Opportunity:
    x: float
    y: float
    vx: float
    vy: float
    std: float
    deadline_ns: int
    bounces: int = 0


@dataclass(frozen=True)
class Stroke:
    puck: Opportunity
    x: float
    y: float
    vx: float
    vy: float
    bank: int           # -1 or +1 for the side rail, 0 for a direct return
    aim_y: float
    from_paddle: bool   # designed to reach contact in one motion

    preparing: bool = False
    on_ready: bool = False

    @property
    def redirect(self):
        return self.vx == self.vy == 0.0


def profile(distance, vmax, accel):
    """Rest-to-rest trapezoid (or triangle): total time, peak speed, ramp distance."""
    peak = min(vmax, math.sqrt(distance * accel))
    ramp = 0.5 * peak * peak / accel
    duration = distance / peak + peak / accel if distance > 0 else 0.0
    return duration, peak, ramp


def through_contact(runup, follow, vmax, accel):
    """Time and speed at contact on the fastest straight rest-to-rest stroke."""
    total, peak, ramp = profile(runup + follow, vmax, accel)
    if runup <= ramp:
        speed = math.sqrt(2 * accel * runup)
        return speed / accel, speed
    if follow <= ramp:
        speed = math.sqrt(2 * accel * follow)
        return total - speed / accel, speed
    return peak / accel + (runup - ramp) / peak, peak


class ReturnPlanner:
    def __init__(self, params, *, box=None, move_speed=0.2, acceleration=1.0,
                 dispatch_margin=0.070, timing_tolerance=0.04, corner_radius=0.0,
                 confirm_frames=2):
        if (not all(math.isfinite(v) and v > 0 for v in
                    (move_speed, acceleration, timing_tolerance)) or
                not 0 <= dispatch_margin < math.inf or
                not 0 <= corner_radius <= min(params.width, params.length) / 2 or
                not 1 <= confirm_frames <= 10):
            raise ValueError('invalid offensive motion or confirmation settings')
        self.p = params
        self.goal_x = params.length / 2
        self.goal_y = 0.0
        self.move_speed = move_speed
        self.acceleration = acceleration
        self.margin = dispatch_margin
        self.time_tol_ns = round(timing_tolerance * 1e9)
        self.corner = corner_radius
        r = params.paddle_radius
        self.box = box
        self.xmin, self.xmax = -params.length / 2 + r, -r
        self.ymin, self.ymax = -params.width / 2 + r, params.width / 2 - r
        if box is not None:
            self.xmin, self.xmax = max(self.xmin, box.x_min), min(self.xmax, box.x_max)
            self.ymin, self.ymax = max(self.ymin, box.y_min), min(self.ymax, box.y_max)
        if self.xmin >= self.xmax or self.ymin >= self.ymax:
            raise ValueError('play box and robot half have no common stroke area')
        self.history = deque(maxlen=confirm_frames)
        self.ready_history = deque(maxlen=7)
        self.travel_times = None
        self.reset()

    def reset(self):
        self.history.clear()
        self.active = None
        self.spent = False
        self.pass_end_ns = 0
        self.interrupted = False
        self.ready_history.clear()
        self.ready = None
        self.forward_plane = None

    def abandon(self, *, interrupted=False):
        self.interrupted |= interrupted
        self.history.clear()
        self.ready_history.clear()
        self.ready = None
        self.forward_plane = None
        if self.active:
            self.active = None
            self.spent = True

    def reject(self, deadline_ns):
        """Stop offering a swing the arm could not execute for this incoming pass."""
        if self.active and abs(deadline_ns - self.active.puck.deadline_ns) <= self.time_tol_ns:
            self.abandon()

    def inside(self, x, y):
        if not (self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax):
            return False
        if self.box is not None and not self.box.contains(x, y):
            return False
        if self.corner <= self.p.paddle_radius:
            return True
        dx = max(0., abs(x) - (self.p.length / 2 - self.corner))
        dy = max(0., abs(y) - (self.p.width / 2 - self.corner))
        return dx*dx + dy*dy <= (self.corner - self.p.paddle_radius)**2

    @property
    def home(self):
        point = (self.p.line_x, min(self.ymax, max(self.ymin, self.goal_y)))
        return self.box.clamp(*point) if self.box else point

    def consistent(self, old, new):
        return (abs(new.y - old.y) <= self.p.commit_tolerance and
                abs(new.deadline_ns - old.deadline_ns) <= self.time_tol_ns and
                math.hypot(new.vx - old.vx, new.vy - old.vy) <=
                max(0.04, 0.12 * math.hypot(old.vx, old.vy)))

    def still_returns(self, stroke, o, table):
        """Intersect the revised relative flight with the moving paddle near contact."""
        rx, ry = o.x - stroke.x, o.y - stroke.y
        vx, vy = o.vx - stroke.vx, o.vy - stroke.vy
        gap = self.p.puck_radius + self.p.paddle_radius
        dot = rx*vx + ry*vy
        v2 = vx*vx + vy*vy
        c = rx*rx + ry*ry - gap*gap
        discriminant = dot*dot - v2*c
        if dot >= 0 or discriminant <= 0:
            return False
        dt = c / (-dot + math.sqrt(discriminant))
        if abs(dt) * 1e9 > self.time_tol_ns:
            return False
        nx, ny = (rx + dt*vx)/gap, (ry + dt*vy)/gap
        impulse = -(1 + self.p.impact_restitution) * (vx*nx + vy*ny)
        ox, oy = o.vx + impulse*nx, o.vy + impulse*ny
        dx = self.goal_x - (o.x + dt*o.vx)
        # A scoring attempt can finish as a defensive clearance after a small revision.
        return impulse > 0 and ox > table.drag * dx and ox >= 0.20 * math.hypot(ox, oy)

    def waiting_point(self, o):
        p = self.p
        gap = p.puck_radius + p.paddle_radius
        # Leave the short run-up available. At this depth a waiting disk can
        # redirect the puck even if a swing never becomes feasible.
        delay = min(self.time_tol_ns * 1e-9, 0.16 * p.strike_travel / -o.vx)
        px, py = o.x + delay * o.vx, o.y + delay * o.vy
        if abs(py) > p.width / 2 - p.puck_radius:
            return None
        dx, dy = self.goal_x - px, self.goal_y - py
        length = math.hypot(dx, dy)
        ux, uy = dx / length, dy / length
        speed = stationary_return_speed(o.vx, o.vy, ux, uy, p.impact_restitution)
        ix, iy = speed*ux - o.vx, speed*uy - o.vy
        impulse = math.hypot(ix, iy)
        x, y = px - gap*ix/impulse, py - gap*iy/impulse
        if not self.inside(x, y):
            return None
        return x, y, replace(o, x=px, y=py, deadline_ns=o.deadline_ns + round(delay * 1e9))

    def positioning_time(self, paddle, target, vmax, accel):
        """Use a checked rest-to-rest time for staging or a passive redirect when available."""
        if self.travel_times is not None:
            seconds = self.travel_times.estimate(paddle, target, vmax / self.move_speed, dispatch=0.0)
            if seconds is not None:
                return seconds
        return profile(math.dist(paddle, target), vmax, accel)[0]

    def prepare(self, observed, now_ns, paddle, scale, arm_eta):
        """Advance into a reachable slow pass, or shape the first block at home."""
        p = self.p
        gap = p.puck_radius + p.paddle_radius
        home_plane = round(p.line_x + gap + 0.16 * p.strike_travel, 6)
        if self.forward_plane is None and len(self.history) >= 2:
            previous = self.history[-2]
            vmax, accel = self.move_speed * scale, self.acceleration * scale**2
            tap_time, _ = through_contact(0.16*p.strike_travel, p.strike_travel, vmax, accel)
            for plane, o in sorted(observed.items(), reverse=True):
                old = previous.get(plane)
                if (plane <= home_plane or old is None or abs(o.y - old.y) > p.commit_tolerance or
                        abs(o.deadline_ns - old.deadline_ns) > self.time_tol_ns):
                    continue
                point = self.waiting_point(o)
                if point is None:
                    continue
                stage_time = self.positioning_time(paddle, point[:2], vmax, accel)
                if (o.deadline_ns - now_ns)*1e-9 >= arm_eta + 2*self.margin + stage_time + tap_time:
                    self.forward_plane = plane
                    self.ready_history.clear()
                    self.ready = None
                    break
        o = observed.get(self.forward_plane or home_plane)
        if o is None:
            # The sampled plane is a few mm ahead of the waiting contact.
            # Retain that position only through its already predicted arrival.
            if self.ready and now_ns < self.ready.puck.deadline_ns <= now_ns + self.time_tol_ns:
                return self.ready, self.ready.puck
            self.forward_plane = None
            self.ready_history.clear()
            self.ready = None
            return None
        point = self.waiting_point(o)
        if point is None:
            return None
        x, y, contact = point
        at = contact.deadline_ns
        # Successive frames estimate the same contact. Suppress isolated lateral
        # spikes, then settle the paddle before impact while the face still covers it.
        if self.ready and abs(y - self.ready.y) >= gap:
            self.ready_history.clear()
        self.ready_history.append((now_ns, y))
        while now_ns - self.ready_history[0][0] > 120_000_000:
            self.ready_history.popleft()
        y = median(sample[1] for sample in self.ready_history)
        if (self.ready and (at - now_ns) * 1e-9 <= self.margin and
                abs(y - self.ready.y) <= p.commit_tolerance):
            x, y = self.ready.x, self.ready.y
        if not self.inside(x, y):
            return None
        self.ready = Stroke(contact, x, y, 0., 0., 0, self.goal_y, False, preparing=True)
        return self.ready, contact

    def update(self, opportunities, *, valid, incoming, now_ns, paddle, scale, arm_eta, table, travel_times=None):
        """Return a stage/redirect/swing with its current deadline, or defer to defense."""
        p = self.p
        self.travel_times = travel_times
        if not valid or not (0 < scale <= 1 and self.acceleration * scale**2 > 0 and
                             math.isfinite(arm_eta) and arm_eta >= 0 and self.inside(*paddle)):
            self.abandon(interrupted=True)
            return None
        if self.interrupted and self.spent and now_ns > self.pass_end_ns + self.time_tol_ns:
            self.reset()
        self.interrupted = False
        if not incoming:
            self.reset()
            return None
        observed = {round(o.x, 6): o for o in opportunities
                  if all(map(math.isfinite, (o.x, o.y, o.vx, o.vy, o.std))) and
                  -p.length / 2 < o.x < 0 and abs(o.y) <= table.side_wall + 1e-8 and o.vx < 0 and
                  0 <= o.std <= 2*(p.puck_radius + p.paddle_radius) and o.deadline_ns > now_ns}
        self.history.append(observed)
        std_limit = p.max_commit_std + (p.hysteresis if self.active else 0.0)
        usable = {plane: o for plane, o in observed.items() if o.std <= std_limit}
        if self.active:
            s = self.active
            o = usable.get(round(s.puck.x, 6))
            if (o and abs(o.deadline_ns - s.puck.deadline_ns) <= self.time_tol_ns and
                    abs(o.y - s.puck.y) <= min(2*p.commit_tolerance, (p.puck_radius + p.paddle_radius)/2) and
                    self.still_returns(s, o, table) and
                    math.hypot(s.vx, s.vy) <= min(self.move_speed, p.strike_max_speed) * scale + 1e-12):
                return s, o
            self.abandon()
        if self.spent:
            return None
        if len(self.history) < self.history.maxlen:
            return self.prepare(observed, now_ns, paddle, scale, arm_eta)

        best_cost = math.inf
        for plane, o in usable.items():
            if not all(plane in frame and frame[plane].std <= p.max_commit_std and
                       self.consistent(frame[plane], o) for frame in self.history):
                continue
            remaining = (o.deadline_ns - now_ns) * 1e-9
            budget = remaining - arm_eta - self.margin
            if budget <= 0:
                continue
            result = self.choose_at(o, paddle, scale, budget, remaining, table, best_cost)
            if result:
                best_cost, self.active = result
        if self.active:
            self.pass_end_ns = max(o.deadline_ns for o in observed.values())
            return self.active, self.active.puck
        return self.prepare(observed, now_ns, paddle, scale, arm_eta)

    def lanes(self, o, mouth, table):
        p = self.p
        dx = self.goal_x - o.x
        for bank in (0, -1, 1):
            for offset in (0.0, -0.6 * mouth, 0.6 * mouth):
                aim_y = self.goal_y + offset
                dy = aim_y - o.y
                if bank:
                    if table.restitution == 0:
                        continue
                    rail = bank * table.side_wall
                    dy = rail - o.y + (rail - aim_y) / table.restitution
                    bounce_x = o.x + dx * (rail - o.y) / dy
                    if abs(bounce_x) >= p.length / 2 - max(self.corner, p.puck_radius):
                        continue
                length = math.hypot(dx, dy)
                # Express lane preferences in seconds of expected goal arrival time.
                penalty = 0.08 * abs(bank) + 0.025 * abs(offset) / mouth
                yield bank, aim_y, dx / length, dy / length, length, penalty

    def fit_motion(self, x, y, nx, ny, normal_speed, paddle, vmax, accel, cap, budget, staged):
        """Return feasible (vx, vy, single motion, setup cost) for a disk collision."""
        travel = self.p.strike_travel
        ax, ay = x - paddle[0], y - paddle[1]
        runup = math.hypot(ax, ay)
        if normal_speed == 0:
            setup = self.positioning_time(paddle, (x, y), vmax, accel)
            if setup <= budget:
                return 0.0, 0.0, False, setup
            return None

        # Only the normal component of paddle velocity transfers momentum.
        # A diagonal path from the measured paddle can produce the same return.
        if ax > 0 and runup > 0.002:
            fx, fy = ax / runup, ay / runup
            projection = fx*nx + fy*ny
            follow = follow_through_distance((x, y), (fx, fy), runup, travel, self.inside)
            if projection > 0 and self.inside(x + follow*fx, y + follow*fy):
                t_hit, peak = through_contact(runup, follow, vmax, accel)
                speed = normal_speed / projection
                if speed <= min(cap, peak) + 1e-12 and t_hit * peak / speed <= budget:
                    return speed*fx, speed*fy, True, 0.0

        sx, sy = x - travel*nx, y - travel*ny
        if self.inside(sx, sy) and self.inside(x + travel*nx, y + travel*ny):
            setup = self.positioning_time(paddle, (sx, sy), vmax, accel) + self.margin
            t_hit, peak = staged
            if setup + t_hit * peak / normal_speed <= budget:
                return normal_speed*nx, normal_speed*ny, False, setup
        return None

    def choose_at(self, o, paddle, scale, budget, remaining, table, best_cost):
        p = self.p
        mouth = p.goal_width / 2 - p.puck_radius - 2 * o.std
        if mouth <= 0:
            return None
        gap = p.puck_radius + p.paddle_radius
        vmax, accel = self.move_speed * scale, self.acceleration * scale**2
        staged = through_contact(p.strike_travel, p.strike_travel, vmax, accel)
        cap = min(p.strike_max_speed * scale, staged[1])
        e = p.impact_restitution
        best = None
        for bank, aim_y, ux, uy, length, penalty in self.lanes(o, mouth, table):
            passive = stationary_return_speed(o.vx, o.vy, ux, uy, e)
            boost = (1 + e) * cap
            preferred = min(1.0, max(0.25, (p.shot_speed - passive) / boost))
            for fraction in (1.0, 0.75, 0.5, 0.25, preferred, 0.0):
                speed = passive + fraction * boost
                if speed <= table.drag * length:
                    continue
                coast = length / speed
                flight = -math.log1p(-table.drag * coast) / table.drag if table.drag else coast
                cost = remaining + flight + penalty
                if cost >= best_cost:
                    continue
                ix, iy = speed * ux - o.vx, speed * uy - o.vy
                impulse = math.hypot(ix, iy)
                nx, ny = ix / impulse, iy / impulse
                normal_speed = 0.0
                if fraction:
                    normal_speed = o.vx*nx + o.vy*ny + impulse / (1 + e)
                    if not 0.018 <= normal_speed <= cap + 1e-12:
                        continue
                x, y = o.x - gap*nx, o.y - gap*ny
                if self.inside(x, y):
                    motion = self.fit_motion(x, y, nx, ny, normal_speed, paddle, vmax, accel, cap, budget, staged)
                    if motion:
                        vx, vy, single_motion, setup = motion
                        if cost + setup < best_cost:
                            best_cost = cost + setup
                            best = Stroke(o, x, y, vx, vy, bank, aim_y, single_motion)
        return (best_cost, best) if best else None
