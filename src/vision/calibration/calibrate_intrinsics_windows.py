r"""Windows entry point: calibrate the webcam lens offline from the photos in calibration/images.

    python src\vision\calibration\calibrate_intrinsics_windows.py

Needs only Python with NumPy and OpenCV (python -m pip install numpy opencv-python).
Keep this file next to calibrate_intrinsics.py. Copy the resulting intrinsics.yaml to
src/vision/calibration/ on the lab PC.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_intrinsics import IMAGE_DIR, main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["--images", str(IMAGE_DIR)]))
