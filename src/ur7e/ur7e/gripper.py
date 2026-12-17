"""Robotiq Hand-E client over the UR URCap socket (pure Python, no rclpy).

The lab's `ur7e_utils enable_gripper` node talks to the same socket
(<robot_ip>:63352) but only ever sends POS 0 (open) or POS 255 (full close,
full force). The socket accepts any position / speed / force, which is what we
need to hold the foam striker cube without crushing it.

Protocol (ASCII, one command per line):
    SET <VAR> <value>\\n   -> "ack"
    GET <VAR>\\n           -> "<VAR> <value>"
Registers used here (all 0-255):
    ACT  activate (1)              GTO  go-to enable (1 = move to POS)
    POS  requested/actual position: 0 = fully open, 255 = fully closed
    SPE  speed                     FOR  force (0 = gentlest)
    PRE  echo of the requested position
    OBJ  0 = moving, 1 = stopped on contact while OPENING,
         2 = stopped on contact while CLOSING (object gripped),
         3 = reached the requested position, no contact
    STA  0 = reset, 1 = activating, 3 = activated
    FLT  fault code (0 = none)

Position -> finger gap: Hand-E has a 50 mm total stroke (25 mm per finger).
`counts_to_gap_mm` uses a linear 0..255 -> 50..0 mm estimate; check it with
calipers on your gripper and pass the measured values.
"""

import socket
import time

DEFAULT_PORT = 63352

OBJ_MEANING = {
    0: 'moving',
    1: 'stopped on contact (opening)',
    2: 'OBJECT GRIPPED (stopped on contact while closing)',
    3: 'at requested position, no contact',
}


def counts_to_gap_mm(pos, open_gap_mm=50.0, closed_gap_mm=0.0):
    """Estimated distance between the fingers for a POS value (linear)."""
    pos = max(0, min(255, pos))
    return open_gap_mm + (closed_gap_mm - open_gap_mm) * pos / 255.0


def gap_mm_to_counts(gap_mm, open_gap_mm=50.0, closed_gap_mm=0.0):
    """Inverse of counts_to_gap_mm, rounded and clamped to 0..255."""
    frac = (open_gap_mm - gap_mm) / (open_gap_mm - closed_gap_mm)
    return int(round(max(0.0, min(1.0, frac)) * 255))


class RobotiqGripper:
    """Persistent socket connection to the Hand-E. Methods block."""

    def __init__(self, host, port=DEFAULT_PORT, timeout=2.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.timeout = timeout
        self.sock.settimeout(timeout)
        self._buf = b''

    def close(self):
        self.sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- raw protocol ------------------------------------------------------
    def _readline(self):
        """Read one reply. The URCap does NOT always end replies with a newline
        (SET -> b'ack' with no terminator), so a reply ends at a newline OR when
        the socket goes quiet for a moment after some data arrived."""
        while b'\n' not in self._buf:
            if self._buf:
                # got a partial reply with no newline: wait briefly for more
                self.sock.settimeout(0.05)
                try:
                    chunk = self.sock.recv(1024)
                except (socket.timeout, TimeoutError):
                    chunk = None
                finally:
                    self.sock.settimeout(self.timeout)
                if chunk is None:        # quiet -> treat buffer as the full reply
                    line, self._buf = self._buf, b''
                    return line.decode('ascii').strip()
            else:
                chunk = self.sock.recv(1024)
            if not chunk:
                raise ConnectionError('gripper socket closed')
            self._buf += chunk
        line, self._buf = self._buf.split(b'\n', 1)
        return line.decode('ascii').strip()

    def set(self, var, value):
        self.sock.sendall(f'SET {var} {int(value)}\n'.encode('ascii'))
        reply = self._readline()
        if reply != 'ack':
            raise RuntimeError(f'SET {var} {value}: unexpected reply {reply!r}')

    def get(self, var):
        self.sock.sendall(f'GET {var}\n'.encode('ascii'))
        reply = self._readline().split()
        if len(reply) != 2 or reply[0] != var:
            raise RuntimeError(f'GET {var}: unexpected reply {reply!r}')
        return int(reply[1])

    # ---- high level --------------------------------------------------------
    def is_active(self):
        return self.get('STA') == 3

    def activate(self, timeout=10.0):
        """Activate if needed. NOTE: activating a reset gripper makes the
        fingers sweep their full stroke, so keep the cube OUT while it does."""
        if self.is_active():
            return False
        self.set('ACT', 1)
        t0 = time.time()
        while not self.is_active():
            if time.time() - t0 > timeout:
                raise TimeoutError('gripper did not activate')
            time.sleep(0.1)
        return True

    def status(self):
        return {k: self.get(k) for k in ('POS', 'PRE', 'OBJ', 'SPE', 'FOR', 'STA', 'FLT')}

    def move(self, pos, speed=None, force=None, wait=True, timeout=5.0):
        """Go to `pos` (0 open .. 255 closed). Returns (final_pos, obj)."""
        pos = max(0, min(255, int(pos)))
        if speed is not None:
            self.set('SPE', max(0, min(255, int(speed))))
        if force is not None:
            self.set('FOR', max(0, min(255, int(force))))
        self.set('POS', pos)
        self.set('GTO', 1)
        if not wait:
            return None
        # PRE updates once the gripper has taken the new goal; then wait for OBJ != 0
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            requested, obj = self.get('PRE'), self.get('OBJ')
            if requested == pos and obj in (1, 2, 3):
                return self.get('POS'), obj
            time.sleep(0.02)
        raise TimeoutError(f'Gripper did not finish position {pos}: {self.status()}')
