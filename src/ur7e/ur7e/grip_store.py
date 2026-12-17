"""Remember the play height from the startup pick-and-place (pure Python).

``pick_striker --place`` ends with the striker resting on the air hockey table at
``place.bottom_height`` (just touching). The wrist height at that moment is THE
play height for this grip: exact, no camera involved. It is saved here and
``arm_controller_node`` holds the wrist at exactly that height while playing (and
never lower).

The value belongs to one grip, so it must come from the current startup: files
older than ``max_age_h`` are refused.
"""

import os
import time

import yaml

DEFAULT_PATH = '~/.ros/airhockey/striker_grip.yaml'
BOUNDARY_PATH = '~/.ros/airhockey/table_boundary.yaml'   # written by `ros2 run ur7e table_boundary`


def save(data: dict, path: str = DEFAULT_PATH, header: str = None) -> str:
    path = os.path.expanduser(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = dict(data, saved_unix=time.time(),
                saved_local=time.strftime('%Y-%m-%d %H:%M:%S'))
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        f.write(header or ('# Written by `ros2 run ur7e pick_striker --place`. Play height for the\n'
                           '# current grip; arm_controller_node refuses files older than its max age.\n'))
        yaml.safe_dump(data, f, sort_keys=False)
    os.replace(tmp, path)            # atomic: a reader never sees half a file
    return path


def load(path: str = DEFAULT_PATH, max_age_h: float = 6.0, required=('play_wrist_z',),
         how_to_fix: str = 'run `pick_striker --place`') -> dict:
    """Returns the saved dict. Raises RuntimeError with a readable reason otherwise."""
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        raise RuntimeError(f'{path} does not exist: {how_to_fix} first')
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    missing = [k for k in tuple(required) + ('saved_unix',) if k not in data]
    if missing:
        raise RuntimeError(f'{path} is missing {missing}')
    age_h = (time.time() - float(data['saved_unix'])) / 3600.0
    if age_h > max_age_h:
        raise RuntimeError(f'{path} is {age_h:.1f} h old (> {max_age_h:.1f} h): too old, '
                           f'{how_to_fix} again')
    return data
