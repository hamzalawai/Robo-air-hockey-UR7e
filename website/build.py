"""Build the GitHub Pages site into _site/.

Copies the static page from website/ and the Python files the in-browser
simulator needs, so the site always runs the code in this repository.

    python website/build.py
    python -m http.server -d _site 8000
"""

import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '_site'
SIM_FILES = [
    'tools/play_sim.py',
    'tools/airhockey_sim.py',
    'src/prediction/prediction/__init__.py',
    'src/prediction/prediction/intercept.py',
    'src/prediction/prediction/puck_physics.py',
    'src/vision/vision/__init__.py',
    'src/vision/vision/kalman.py',
    'src/airhockey_bringup/config/demo_table.yaml',
    'src/airhockey_bringup/config/vision.yaml',
    'src/airhockey_bringup/config/prediction.yaml',
]


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(ROOT / 'website', OUT, ignore=shutil.ignore_patterns('build.py', '__pycache__'))
    for path in SIM_FILES:
        target = OUT / 'py' / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
    (OUT / 'py' / 'manifest.json').write_text(json.dumps(SIM_FILES))
    (OUT / '.nojekyll').write_text('')
    print(f'Built {OUT}')


if __name__ == '__main__':
    main()
