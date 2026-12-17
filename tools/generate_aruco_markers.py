"""Create a printable SVG of the two overhead DICT_4X4_50 calibration markers."""

import argparse
import math
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size-mm', type=float, default=50)
    parser.add_argument('--ids', type=int, nargs=2, default=(0, 1))
    parser.add_argument('--out', type=Path, default=Path('markers.svg'))
    options = parser.parse_args()
    size = options.size_mm
    if not 0 < size < math.inf or len(set(options.ids)) != 2 or not all(0 <= i < 50 for i in options.ids):
        parser.error('set a positive marker width and two distinct IDs between 0 and 49')
    if not hasattr(cv2, 'aruco'):
        parser.error('OpenCV must include the ArUco module')
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    page_width, page_height = 2 * size + 30, size + 25
    tags = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{page_width:g}mm" '
            f'height="{page_height:g}mm" viewBox="0 0 {page_width:g} {page_height:g}">']
    cell = size / 6
    for index, marker_id in enumerate(options.ids):
        if hasattr(aruco, 'generateImageMarker'):
            image = aruco.generateImageMarker(dictionary, marker_id, 6)
        else:
            image = aruco.drawMarker(dictionary, marker_id, 6)
        left = 10 + index * (size + 10)
        tags.append(f'<rect x="{left - 3}" y="7" width="{size + 6}" height="{size + 6}" fill="white"/>')
        for y, row in enumerate(image):
            for x, pixel in enumerate(row):
                if pixel == 0:
                    tags.append(f'<rect x="{left + x * cell}" y="{10 + y * cell}" '
                                f'width="{cell}" height="{cell}"/>')
        tags.append(f'<text x="{left}" y="{size + 19}" font-size="4">ID {marker_id} · {size:g} mm</text>')
    tags.append('</svg>')
    options.out.write_text('\n'.join(tags) + '\n', encoding='utf-8')
    print(f'Print {options.out} at full size and measure the outer black border.')


if __name__ == '__main__':
    main()
