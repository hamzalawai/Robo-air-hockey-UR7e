"""Fit the table pose in base_link coordinates from measured point pairs."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml


def fit_transform(table_points, base_points):
    table, base = np.asarray(table_points, dtype=float), np.asarray(base_points, dtype=float)
    if (table.shape != base.shape or table.ndim != 2 or table.shape[1] != 3 or len(table) < 3 or
            not np.isfinite(table).all() or not np.isfinite(base).all()):
        raise ValueError('supply at least three finite XYZ point pairs in meters')
    a, b = table - table.mean(axis=0), base - base.mean(axis=0)
    if min(np.linalg.svd(a, compute_uv=False)[1], np.linalg.svd(b, compute_uv=False)[1]) < 0.01:
        raise ValueError('spread the reference points out in two directions across the table')
    u, _, vt = np.linalg.svd(a.T @ b)
    v = vt.T
    handedness = np.diag([1.0, 1.0, np.linalg.det(v @ u.T)])
    rotation = v @ handedness @ u.T
    translation = base.mean(axis=0) - rotation @ table.mean(axis=0)
    errors = np.linalg.norm(table @ rotation.T + translation - base, axis=1)
    return translation, rotation, errors


def rotation_quaternion(r):
    """Return the normalized XYZW eigenvector corresponding to rotation matrix r."""
    x, y, z = r.diagonal()
    xy, xz, yz = r[0, 1] + r[1, 0], r[0, 2] + r[2, 0], r[1, 2] + r[2, 1]
    wx, wy, wz = r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]
    k = np.array([[x-y-z, xy, xz, wx], [xy, y-x-z, yz, wy],
                  [xz, yz, z-x-y, wz], [wx, wy, wz, x+y+z]])
    _, vectors = np.linalg.eigh(k)
    q = vectors[:, -1]
    return q if q[3] >= 0 else -q


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('points', type=Path, help='YAML with table_points and base_points lists')
    parser.add_argument('--output', type=Path, required=True, help='write calibrated transform YAML here')
    parser.add_argument('--max-error', type=float, default=0.005, help='maximum error of any pair in meters')
    options = parser.parse_args(args)
    try:
        if not 0 < options.max_error < math.inf:
            raise ValueError('max error must be positive and finite')
        data = yaml.safe_load(options.points.read_text(encoding='utf-8'))
        t, r, errors = fit_transform(data['table_points'], data['base_points'])
        if float(errors.max()) > options.max_error:
            raise ValueError(f'largest calibration error {errors.max():.4f} m exceeds the limit')
        result = {
            'parent_frame': 'base_link', 'child_frame': 'table',
            'translation': t.tolist(), 'rotation_xyzw': rotation_quaternion(r).tolist(),
            'fit_residual': float(np.sqrt(np.mean(errors**2))), 'max_residual': float(errors.max()),
        }
        with TemporaryDirectory(dir=options.output.parent) as folder:
            staged = Path(folder) / options.output.name
            staged.write_text(yaml.safe_dump(result, sort_keys=False), encoding='utf-8')
            staged.replace(options.output)
        print(f'Wrote {options.output} ({result["fit_residual"] * 1000:.2f} mm RMS)')
    except (KeyError, TypeError, ValueError, OSError, yaml.YAMLError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
