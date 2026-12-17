"""Interactive tool to find how far to close the Hand-E on the foam striker cube.

No ROS needed: it talks straight to the gripper socket (see gripper.py).

    ros2 run ur7e gripper_tuner                 # IP from $EE106_UR_ROBOT_IP
    ros2 run ur7e gripper_tuner --ip 1.2.3.4 --max-pos 180

Suggested procedure:
  1. Start with the gripper OPEN and the cube held between the fingers by hand.
  2. `t`  -> slow, gentlest close; the gripper stops by itself when it touches
            the cube and reports the TOUCH position.
  3. `+3`, `+3`, ... -> squeeze a few counts at a time; after each, tug on the
            cube and look at the foam. Stop at the first value that holds firmly.
  4. `k good grip` -> logs the current values (CSV) with a note.
  5. `o` to open. Repeat 2-4 a few times to check it's repeatable.

Commands:
  <N>        go to position N (0 = open, 255 = closed)
  +N / -N    step closed / open by N counts
  o          open fully
  t          touch: close slowly toward --max-pos, stop on contact
  s <N>      set speed 0-255         f <N>  set force 0-255 (0 = gentlest)
  ?          print full status        k [note]  log current values to CSV
  h          help                     q      quit (gripper stays where it is)
"""

import argparse
import csv
import os
import re
import sys
import time

try:
    import readline  # noqa: F401  (line editing / history; handles pasted text cleanly)
except ImportError:
    pass

from ur7e.gripper import OBJ_MEANING, RobotiqGripper, counts_to_gap_mm

_ANSI = re.compile(r'\x1b(\[[0-9;?]*[ -/]*[@-~]|[@-Z\\-_])')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ip', default=os.environ.get('EE106_UR_ROBOT_IP'),
                    help='robot IP (default: $EE106_UR_ROBOT_IP)')
    ap.add_argument('--port', type=int, default=63352)
    ap.add_argument('--speed', type=int, default=30, help='initial speed 0-255 (default 30, slow)')
    ap.add_argument('--force', type=int, default=0, help='initial force 0-255 (default 0, gentlest)')
    ap.add_argument('--max-pos', type=int, default=180,
                    help='refuse to close past this position (default 180)')
    ap.add_argument('--open-gap-mm', type=float, default=50.0,
                    help='measured finger gap at POS 0, for the mm estimate')
    ap.add_argument('--closed-gap-mm', type=float, default=0.0,
                    help='measured finger gap at POS 255, for the mm estimate')
    ap.add_argument('--log', default='gripper_trials.csv', help='CSV file for `k` entries')
    # ros2 run appends --ros-args ...; ignore anything after it
    if argv is None:
        argv = sys.argv[1:]
    if '--ros-args' in argv:
        argv = argv[:argv.index('--ros-args')]
    args = ap.parse_args(argv)

    if not args.ip:
        ap.error('no robot IP: set EE106_UR_ROBOT_IP or pass --ip')

    def gap(p):
        return counts_to_gap_mm(p, args.open_gap_mm, args.closed_gap_mm)

    def report(pos, obj):
        print(f'  POS {pos:3d}  (~{gap(pos):5.1f} mm gap, ~{(gap(0) - gap(pos)) / 2:4.1f} mm '
              f'per finger from open)  OBJ {obj}: {OBJ_MEANING.get(obj, "?")}')

    print(f'Connecting to gripper at {args.ip}:{args.port} ...')
    g = RobotiqGripper(args.ip, args.port)
    if not g.is_active():
        input('Gripper is not activated. Activation sweeps the fingers through their FULL '
              'stroke.\nTake the cube OUT of the gripper, then press Enter to activate '
              '(Ctrl+C to abort)...')
        g.activate()
        print('Activated.')
    speed, force = args.speed, args.force
    g.set('SPE', speed)
    g.set('FOR', force)
    st = g.status()
    print(f'Ready. speed={speed} force={force} max_pos={args.max_pos}')
    report(st['POS'], st['OBJ'])
    print("Type 'h' for help.")

    def go(target):
        if target > args.max_pos:
            print(f'  refused: {target} > --max-pos {args.max_pos} (restart with a higher '
                  f'--max-pos if you really mean it)')
            return
        target = max(0, target)
        report(*g.move(target, speed=speed, force=force))

    while True:
        try:
            raw = input('grip> ')
        except (EOFError, KeyboardInterrupt):
            print()
            break
        # drop terminal escape codes (e.g. bracketed-paste markers) and junk chars
        line = _ANSI.sub('', raw)
        line = ''.join(ch for ch in line if ch.isprintable()).strip().lower()
        if line != raw.strip().lower():
            print(f'  (cleaned input {raw!r} -> {line!r})')
        if not line:
            continue
        cmd, *rest = line.split(maxsplit=1)
        arg = rest[0] if rest else ''
        try:
            if cmd in ('q', 'quit', 'exit'):
                break
            elif cmd in ('h', 'help'):
                print(__doc__.split('Commands:')[1])
            elif cmd == 'o':
                report(*g.move(0, speed=speed, force=force))
            elif cmd == 't':
                print(f'  closing slowly toward {args.max_pos}, will stop on contact ...')
                pos, obj = g.move(args.max_pos, speed=speed, force=force, timeout=15.0)
                report(pos, obj)
                if obj == 2:
                    print(f'  -> touched the cube at POS {pos}. Now squeeze with +2 / +3 steps.')
                else:
                    print('  -> no contact before --max-pos. Is the cube between the fingers?')
            elif cmd == 's':
                speed = max(0, min(255, int(arg)))
                print(f'  speed = {speed}')
            elif cmd == 'f':
                force = max(0, min(255, int(arg)))
                print(f'  force = {force}')
            elif cmd == '?':
                st = g.status()
                print('  ' + '  '.join(f'{k}={v}' for k, v in st.items()))
                report(st['POS'], st['OBJ'])
            elif cmd == 'k':
                st = g.status()
                new = not os.path.exists(args.log)
                with open(args.log, 'a', newline='') as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(['time', 'requested_pos', 'actual_pos', 'est_gap_mm',
                                    'obj', 'speed', 'force', 'note'])
                    w.writerow([time.strftime('%Y-%m-%d %H:%M:%S'), st['PRE'], st['POS'],
                                f'{gap(st["POS"]):.1f}', st['OBJ'], st['SPE'], st['FOR'], arg])
                print(f'  logged to {os.path.abspath(args.log)}')
            elif cmd[0] in '+-' and cmd[1:].isdigit():
                # after stopping on contact, PRE is the far goal; step from where we are
                base = g.get('PRE') if g.get('OBJ') == 3 else g.get('POS')
                go(base + int(cmd))
            elif cmd.isdigit():
                go(int(cmd))
            else:
                print(f"  unknown command {cmd!r}, 'h' for help")
        except (ValueError, RuntimeError, OSError) as e:
            print(f'  error: {e}')

    g.close()
    print('Bye (gripper left where it is; `o` next time or call /reset_gripper to open).')


if __name__ == '__main__':
    main()
