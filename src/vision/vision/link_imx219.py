"""UDP link between the Jetson puck tracker and the lab PC (IMX219 pipeline).

    Jetson Orin Nano                                   lab PC
    jetson_tracker_imx219.py  --- USB-C cable --->     puck_tracker_node_imx219.py (ROS 2)
      JetsonLink (listens on 5005)                       PcLink (listens on 5006)

Plugging the Jetson's USB-C port into the PC gives a USB network link (L4T "USB device
mode"): the Jetson is 192.168.55.1 and the PC gets 192.168.55.100. Any other network
(Ethernet, Wi-Fi) works too; only the addresses change.

Why plain UDP and not ROS on the Jetson: the Jetson runs Ubuntu 24.04 (ROS 2 Jazzy at
best) and the lab PC runs Humble in a distrobox; cross-distro DDS discovery over a USB
gadget is fragile. A 258-byte datagram per frame is simple, needs no ROS install on the
Jetson, and adds well under a millisecond.

Clocks: the Jetson stamps each frame with its own CLOCK_MONOTONIC (time.monotonic_ns).
The PC measures the offset to its system clock (the ROS clock) with ping/pong round trips
(NTP style, smallest round trip of the last few seconds, see ClockSync) and converts every
stamp, so prediction sees frame delivery times on its own clock, exactly as with the USB
webcam on the PC. No chrony/NTP setup and no root access are needed on either machine.

Datagrams (little endian), each starts with HEADER: magic b'AH', version, kind.
    STATE   Jetson -> PC  every frame: detection + Kalman state (struct, 258 bytes)
    POSE    Jetson -> PC  JSON, camera pose (on change and every 2 s)
    STATUS  Jetson -> PC  JSON, fps / processing time / temperature, once a second
    IMAGE   Jetson -> PC  JPEG in <= 60 kB chunks (debug view or raw frames), on request
    PONG    Jetson -> PC  reply to PING
    HELLO   PC -> Jetson  JSON, "I am here, send to me" + what images to send (2 Hz)
    PING    PC -> Jetson  clock sync request (10 Hz)

No ROS and no OpenCV imports: both ends and the tests use this file as is.

Check the link without ROS (on the PC, while the Jetson tracker runs):
    python3 -m vision.link_imx219 --jetson-host 192.168.55.1
"""

from collections import deque
from dataclasses import dataclass, field
import json
import math
import os
import socket
import struct
import threading
import time

MAGIC, VERSION = b'AH', 1
JETSON_PORT = 5005           # the Jetson listens here (HELLO, PING)
PC_PORT = 5006               # the PC listens here (STATE, POSE, STATUS, IMAGE, PONG)
JETSON_USB_IP = '192.168.55.1'
PC_USB_IP = '192.168.55.100'

STATE, POSE, STATUS, IMAGE, PONG = 1, 2, 3, 4, 5
HELLO, PING = 16, 17

IMAGE_DEBUG, IMAGE_RAW = 0, 1
MAX_CHUNK = 60000            # below the 65507-byte UDP payload limit

HEADER = struct.Struct('<2sBB')
# session, seq, frame_ns, send_ns, read_wait_ns, processing_ns, status, detected, confidence,
# u, v, radius_px, det_x, det_y, x, y, vx, vy, time_since_detection, covariance[16]
STATE_BODY = struct.Struct('<II4qBBf10d16d')
PING_BODY = struct.Struct('<Iq')                 # seq, pc_send_ns
PONG_BODY = struct.Struct('<Iqqq')               # seq, pc_send_ns, jetson_recv_ns, jetson_send_ns
IMAGE_BODY = struct.Struct('<IqHHB')             # image_id, frame_ns, chunk, chunks, purpose


@dataclass
class StateMsg:
    """One tracked frame, the content of PuckDetection + PuckState plus timing."""
    session: int = 0
    seq: int = 0
    frame_ns: int = 0            # Jetson CLOCK_MONOTONIC when the frame was delivered
    send_ns: int = 0             # Jetson CLOCK_MONOTONIC when this datagram was sent
    read_wait_ns: int = 0        # time the tracker waited for this frame
    processing_ns: int = 0       # frame delivery -> send
    status: int = 0              # PuckState.STATUS_*
    detected: bool = False
    confidence: float = 0.0
    u: float = 0.0
    v: float = 0.0
    radius_px: float = 0.0
    det_x: float = 0.0           # raw measurement, table frame (m)
    det_y: float = 0.0
    x: float = 0.0               # Kalman state, table frame (m, m/s)
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    time_since_detection: float = math.inf
    covariance: list = field(default_factory=lambda: [0.0] * 16)


def pack_state(msg: StateMsg) -> bytes:
    return HEADER.pack(MAGIC, VERSION, STATE) + STATE_BODY.pack(
        msg.session, msg.seq, msg.frame_ns, msg.send_ns, msg.read_wait_ns, msg.processing_ns,
        msg.status, bool(msg.detected), msg.confidence, msg.u, msg.v, msg.radius_px,
        msg.det_x, msg.det_y, msg.x, msg.y, msg.vx, msg.vy, msg.time_since_detection,
        *msg.covariance)


def pack_json(kind, obj) -> bytes:
    return HEADER.pack(MAGIC, VERSION, kind) + json.dumps(obj, separators=(',', ':')).encode()


def pack_ping(seq, pc_send_ns) -> bytes:
    return HEADER.pack(MAGIC, VERSION, PING) + PING_BODY.pack(seq, pc_send_ns)


def pack_pong(seq, pc_send_ns, jetson_recv_ns, jetson_send_ns) -> bytes:
    return HEADER.pack(MAGIC, VERSION, PONG) + PONG_BODY.pack(
        seq, pc_send_ns, jetson_recv_ns, jetson_send_ns)


def pack_image_chunks(image_id, frame_ns, purpose, data: bytes):
    """Split one JPEG into datagrams of at most MAX_CHUNK payload bytes."""
    chunks = max(1, math.ceil(len(data) / MAX_CHUNK))
    if chunks > 0xFFFF:
        raise ValueError('image too large')
    head = HEADER.pack(MAGIC, VERSION, IMAGE)
    return [head + IMAGE_BODY.pack(image_id, frame_ns, i, chunks, purpose) +
            data[i * MAX_CHUNK:(i + 1) * MAX_CHUNK] for i in range(chunks)]


def unpack(datagram: bytes):
    """-> (kind, payload) or (None, None) for a datagram that is not ours.

    STATE -> StateMsg, PING -> (seq, pc_send_ns), PONG -> (seq, pc_send_ns, j_recv, j_send),
    IMAGE -> (image_id, frame_ns, chunk, chunks, purpose, bytes), others -> dict (JSON)."""
    if len(datagram) < HEADER.size:
        return None, None
    magic, version, kind = HEADER.unpack_from(datagram)
    if magic != MAGIC or version != VERSION:
        return None, None
    body = datagram[HEADER.size:]
    try:
        if kind == STATE:
            f = STATE_BODY.unpack(body)
            return kind, StateMsg(*f[:6], f[6], bool(f[7]), *f[8:19], list(f[19:]))
        if kind == PING:
            return kind, PING_BODY.unpack(body)
        if kind == PONG:
            return kind, PONG_BODY.unpack(body)
        if kind == IMAGE:
            return kind, (*IMAGE_BODY.unpack_from(body), body[IMAGE_BODY.size:])
        if kind in (POSE, STATUS, HELLO):
            return kind, json.loads(body.decode())
    except (struct.error, ValueError, UnicodeDecodeError):
        pass
    return None, None


class ClockSync:
    """Offset between the Jetson's CLOCK_MONOTONIC and the PC's system clock.

    offset = jetson_ns - pc_ns at the same instant. Each ping/pong gives an estimate that
    is wrong by at most half its round trip; the one with the smallest round trip in the
    last ``window_s`` seconds wins (the classic NTP filter; on the USB link that is a
    few hundred microseconds). If a new sample cannot be reconciled with the current best
    (their error intervals do not overlap), the PC clock was stepped (NTP), so the old
    samples are dropped.
    """

    STEP_MARGIN_NS = 1_000_000

    def __init__(self, window_s=5.0):
        self.window_ns = int(window_s * 1e9)
        self.samples = deque()        # (pc_ns, rtt_ns, offset_ns)
        self.resets = 0

    def add(self, pc_send_ns, jetson_recv_ns, jetson_send_ns, pc_recv_ns):
        """Add one round trip; returns False if it was impossible (negative round trip)."""
        rtt = (pc_recv_ns - pc_send_ns) - (jetson_send_ns - jetson_recv_ns)
        if rtt < 0:
            return False
        offset = ((jetson_recv_ns - pc_send_ns) + (jetson_send_ns - pc_recv_ns)) // 2
        best = self.best()
        if best is not None and abs(offset - best[2]) > (rtt + best[1]) // 2 + self.STEP_MARGIN_NS:
            self.samples.clear()
            self.resets += 1
        self.samples.append((pc_recv_ns, rtt, offset))
        while self.samples and pc_recv_ns - self.samples[0][0] > self.window_ns:
            self.samples.popleft()
        return True

    def best(self):
        return min(self.samples, key=lambda s: s[1]) if self.samples else None

    @property
    def synced(self):
        return bool(self.samples)

    @property
    def offset_ns(self):
        best = self.best()
        return None if best is None else best[2]

    @property
    def rtt_ns(self):
        best = self.best()
        return None if best is None else best[1]

    def reset(self):
        self.samples.clear()

    def to_pc(self, jetson_ns, send_ns=None, pc_recv_ns=None):
        """Jetson monotonic stamp -> PC system-clock ns.

        With the datagram's send and receive times, the result is also capped by what
        that datagram proves (the frame cannot be newer than its receipt minus the time
        it spent on the Jetson), which is also the estimate before the first pong."""
        bound = None
        if send_ns is not None and pc_recv_ns is not None:
            bound = pc_recv_ns - (send_ns - jetson_ns)
        offset = self.offset_ns
        if offset is None:
            return bound
        estimate = jetson_ns - offset
        return estimate if bound is None else min(estimate, bound)


def _make_socket(bind_host, port, timeout=0.2):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if hasattr(socket, 'SIO_UDP_CONNRESET'):          # Windows: ignore ICMP "port unreachable"
        sock.ioctl(socket.SIO_UDP_CONNRESET, False)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 21)
    sock.bind((bind_host, port))
    sock.settimeout(timeout)
    return sock


class _Endpoint:
    """A UDP socket with a receive thread; ``kernel_stamps`` uses SO_TIMESTAMPNS (Linux)
    so receipt times do not include the Python thread's wake-up delay."""

    def __init__(self, bind_host, port, kernel_stamps=False):
        self.sock = _make_socket(bind_host, port)
        self.kernel_stamps = (kernel_stamps and hasattr(socket, 'SO_TIMESTAMPNS') and
                              hasattr(self.sock, 'recvmsg'))
        if self.kernel_stamps:
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_TIMESTAMPNS, 1)
        self.running = False
        self.thread = None

    def recv(self, clock):
        """-> (data, addr, receive time on ``clock``) or None on timeout."""
        try:
            if self.kernel_stamps:
                data, ancillary, _, addr = self.sock.recvmsg(65535, 64)
                for level, kind, payload in ancillary:
                    if level == socket.SOL_SOCKET and kind == socket.SO_TIMESTAMPNS:
                        sec, nsec = struct.unpack('qq', payload[:16])
                        return data, addr, sec * 1_000_000_000 + nsec
                return data, addr, clock()
            data, addr = self.sock.recvfrom(65535)
            return data, addr, clock()
        except (socket.timeout, ConnectionResetError, BlockingIOError):
            return None
        except OSError:
            if not self.running:
                return None
            raise

    def send(self, data, addr):
        try:
            self.sock.sendto(data, addr)
            return True
        except OSError:            # link down (cable out), buffer full: drop, never block
            return False

    def start(self, target):
        self.running = True
        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()

    def close(self):
        self.running = False
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=1.0)
        self.sock.close()


class JetsonLink:
    """Jetson end. Sends to the PC that last said HELLO (else to ``pc_host:pc_port``) and
    answers PINGs from its own thread, so clock sync does not wait for a frame."""

    def __init__(self, listen_port=JETSON_PORT, pc_host=PC_USB_IP, pc_port=PC_PORT,
                 bind_host='0.0.0.0'):
        self.endpoint = _Endpoint(bind_host, listen_port)
        self.peer = (pc_host, int(pc_port)) if pc_host else None
        self.requests = {}           # the last HELLO: which images the PC wants
        self.hello_ns = None         # time.monotonic_ns() of the last HELLO
        self.session = int.from_bytes(os.urandom(4), 'little')
        self.seq = 0
        self.image_id = 0
        self.sent = 0

    def start(self):
        self.endpoint.start(self._loop)
        return self

    def _loop(self):
        while self.endpoint.running:
            got = self.endpoint.recv(time.monotonic_ns)
            if got is None:
                continue
            data, addr, recv_ns = got
            kind, payload = unpack(data)
            if kind == PING:
                seq, pc_send_ns = payload
                self.endpoint.send(pack_pong(seq, pc_send_ns, recv_ns, time.monotonic_ns()), addr)
            elif kind == HELLO and isinstance(payload, dict):
                self.peer = addr
                self.requests = payload
                self.hello_ns = time.monotonic_ns()

    def pc_listening(self, timeout_s=3.0):
        """True while HELLOs keep arriving (the PC node runs)."""
        return self.hello_ns is not None and time.monotonic_ns() - self.hello_ns < timeout_s * 1e9

    def wants(self, key, timeout_s=3.0):
        """A request from the PC's last HELLO (e.g. 'debug_fps'), 0 if it went quiet."""
        return self.requests.get(key, 0) if self.pc_listening(timeout_s) else 0

    def send_state(self, msg: StateMsg):
        if self.peer is None:
            return False
        self.seq += 1
        msg.session, msg.seq = self.session, self.seq
        msg.send_ns = time.monotonic_ns()
        msg.processing_ns = msg.send_ns - msg.frame_ns
        self.sent += 1
        return self.endpoint.send(pack_state(msg), self.peer)

    def send_json(self, kind, obj):
        return self.peer is not None and self.endpoint.send(pack_json(kind, obj), self.peer)

    def send_image(self, purpose, frame_ns, jpeg: bytes):
        if self.peer is None:
            return False
        self.image_id = (self.image_id + 1) & 0xFFFFFFFF
        return all(self.endpoint.send(chunk, self.peer)
                   for chunk in pack_image_chunks(self.image_id, frame_ns, purpose, jpeg))

    def close(self):
        self.endpoint.close()


class PcLink:
    """PC end. Says HELLO (with the image requests) and PINGs the Jetson, keeps the clock
    offset and calls back on every datagram from the receive thread:

        on_state(StateMsg, stamp_ns, recv_ns)   stamp_ns = frame delivery time, PC clock
        on_pose(dict), on_status(dict)
        on_image(purpose, stamp_ns, jpeg bytes)

    Callbacks must be quick (they run in the receive thread)."""

    def __init__(self, jetson_host=JETSON_USB_IP, jetson_port=JETSON_PORT, listen_port=PC_PORT,
                 bind_host='0.0.0.0', ping_period=0.1, hello_period=0.5, sync_window=5.0,
                 on_state=None, on_pose=None, on_status=None, on_image=None):
        self.jetson = (jetson_host, int(jetson_port))
        self.endpoint = _Endpoint(bind_host, listen_port, kernel_stamps=True)
        self.clock = ClockSync(sync_window)
        self.ping_period, self.hello_period = ping_period, hello_period
        self.on_state, self.on_pose = on_state, on_pose
        self.on_status, self.on_image = on_status, on_image
        self.requests = {}
        self.session = None
        self.last_seq = 0
        self.last_stamp_ns = 0
        self.last_state_ns = None     # PC time of the last STATE
        self.received = self.dropped = self.out_of_order = 0
        self._images = {}             # image_id -> [chunks...]
        self._ping_seq = 0
        self._pinger = None

    def start(self):
        self.endpoint.start(self._loop)
        self._pinger = threading.Thread(target=self._ping_loop, daemon=True)
        self._pinger.start()
        return self

    def set_requests(self, **requests):
        """What the Jetson should send besides STATE, e.g. debug_fps=15, image_fps=0."""
        self.requests = dict(requests)

    def _ping_loop(self):
        next_hello = 0.0
        while self.endpoint.running:
            now = time.monotonic()
            if now >= next_hello:
                self.endpoint.send(pack_json(HELLO, self.requests), self.jetson)
                next_hello = now + self.hello_period
            self._ping_seq = (self._ping_seq + 1) & 0xFFFFFFFF
            self.endpoint.send(pack_ping(self._ping_seq, time.time_ns()), self.jetson)
            time.sleep(self.ping_period)

    def _loop(self):
        while self.endpoint.running:
            got = self.endpoint.recv(time.time_ns)
            if got is None:
                continue
            data, _, recv_ns = got
            kind, payload = unpack(data)
            if kind == STATE:
                self._state(payload, recv_ns)
            elif kind == PONG:
                _, pc_send_ns, j_recv, j_send = payload
                self.clock.add(pc_send_ns, j_recv, j_send, recv_ns)
            elif kind == POSE and self.on_pose:
                self.on_pose(payload)
            elif kind == STATUS and self.on_status:
                self.on_status(payload)
            elif kind == IMAGE:
                self._image(payload)

    def _state(self, msg: StateMsg, recv_ns):
        if msg.session != self.session:          # the Jetson tracker (re)started
            if self.session is not None:
                self.clock.reset()               # it may have rebooted: new monotonic clock
            self.session, self.last_seq = msg.session, 0
        elif msg.seq <= self.last_seq:
            self.out_of_order += 1
            return
        elif msg.seq > self.last_seq + 1:
            self.dropped += msg.seq - self.last_seq - 1
        self.last_seq = msg.seq
        self.received += 1
        self.last_state_ns = recv_ns
        stamp = self.clock.to_pc(msg.frame_ns, msg.send_ns, recv_ns)
        stamp = max(stamp, self.last_stamp_ns + 1000)    # keep stamps strictly increasing
        self.last_stamp_ns = stamp
        if self.on_state:
            self.on_state(msg, stamp, recv_ns)

    def _image(self, payload):
        image_id, frame_ns, chunk, chunks, purpose, data = payload
        parts = self._images.setdefault(image_id, [None] * chunks)
        if len(parts) != chunks or chunk >= chunks:
            self._images.pop(image_id, None)
            return
        parts[chunk] = data
        if any(p is None for p in parts):
            if len(self._images) > 8:                # incomplete images: keep only recent ones
                for old in sorted(self._images)[:-4]:
                    self._images.pop(old, None)
            return
        del self._images[image_id]
        stamp = self.clock.to_pc(frame_ns)
        if self.on_image and stamp is not None:
            self.on_image(purpose, stamp, b''.join(parts))

    def close(self):
        self.endpoint.close()
        if self._pinger is not None:
            self._pinger.join(timeout=1.0)


def main(argv=None):
    """Print what arrives from the Jetson tracker for a few seconds (no ROS needed)."""
    import argparse
    parser = argparse.ArgumentParser(description='Check the Jetson -> PC link of the IMX219 tracker.')
    parser.add_argument('--jetson-host', default=JETSON_USB_IP)
    parser.add_argument('--jetson-port', type=int, default=JETSON_PORT)
    parser.add_argument('--listen-port', type=int, default=PC_PORT)
    parser.add_argument('--seconds', type=float, default=5.0)
    args = parser.parse_args(argv)

    latest, ages, statuses = {}, [], []

    def on_state(msg, stamp_ns, recv_ns):
        latest['state'] = msg
        ages.append((time.time_ns() - stamp_ns) / 1e6)

    link = PcLink(args.jetson_host, args.jetson_port, args.listen_port,
                  on_state=on_state, on_status=statuses.append,
                  on_pose=lambda pose: latest.__setitem__('pose', pose)).start()
    print(f'Listening on UDP {args.listen_port}, pinging {args.jetson_host}:{args.jetson_port} '
          f'for {args.seconds:g} s ...', flush=True)
    try:
        time.sleep(args.seconds)
    finally:
        link.close()
    if not link.received:
        print('FAIL. No tracker data arrived. Is jetson_tracker_imx219 running, can you '
              f'`ping {args.jetson_host}`, and is UDP {args.listen_port} free on this PC?')
        return 1
    rate = link.received / args.seconds
    print(f'PASS. {link.received} states ({rate:.1f}/s), {link.dropped} lost, '
          f'{link.out_of_order} out of order.')
    if link.clock.synced:
        print(f'Clock offset {link.clock.offset_ns / 1e9:+.6f} s, best round trip '
              f'{link.clock.rtt_ns / 1e3:.0f} us, {link.clock.resets} clock steps.')
    if ages:
        ages.sort()
        print(f'Frame delivery on the Jetson -> here: median {ages[len(ages) // 2]:.2f} ms, '
              f'max {ages[-1]:.2f} ms (does not include the camera\'s own pipeline delay).')
    if statuses:
        print('Jetson status:', json.dumps(statuses[-1]))
    state = latest.get('state')
    if state is not None:
        print(f'Last state: status {state.status} x {state.x:+.3f} y {state.y:+.3f} '
              f'vx {state.vx:+.2f} vy {state.vy:+.2f}')
    if 'pose' not in latest:
        print('No camera pose received yet (it is re-sent every 2 s).')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
