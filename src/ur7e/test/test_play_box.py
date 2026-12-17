import math

import pytest

from ur7e import play_box as pb
from ur7e.safety import WorkspaceLimits, inside_convex


BOX = pb.PlayBox(-0.356, -0.030, -0.143, 0.143)


def test_identity_rotation_shifts_the_box():
    poly = pb.box_in_base(BOX, (0.208, 0.718, -0.161), (0, 0, 0, 1))
    assert poly[0] == pytest.approx((0.208 - 0.356, 0.718 - 0.143))
    assert pb.signed_area(poly) > 0
    assert inside_convex(poly, 0.208 - 0.324, 0.718)          # semicircle tip
    assert not inside_convex(poly, 0.208 + 0.01, 0.718)       # opponent half


def test_yaw_and_mirror_keep_ccw():
    yaw = math.radians(90)
    poly = pb.box_in_base(BOX, (0, 0, 0), (0, 0, math.sin(yaw / 2), math.cos(yaw / 2)))
    assert pb.signed_area(poly) > 0
    # table +x -> base +y: the back limit x_min is now at base y = -0.356
    assert min(p[1] for p in poly) == pytest.approx(-0.356)
    flipped = pb.box_in_base(BOX, (0, 0, 0), (1, 0, 0, 0))   # 180 deg about x: y mirrors
    assert pb.signed_area(flipped) > 0


def test_clip_and_limits():
    poly = pb.box_in_base(BOX, (0, 0, 0), (0, 0, 0, 1))
    half = ((-1, 0), (0, 0), (0, 1), (-1, 1))                 # y >= 0 only
    clipped = pb.clip_convex(poly, half)
    assert pb.signed_area(clipped) == pytest.approx(0.326 * 0.143)
    assert pb.clip_convex(poly, ((1, 1), (2, 1), (2, 2), (1, 2))) == ()
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    limits = WorkspaceLimits(min(xs), max(xs), min(ys), max(ys), 0.0, poly)
    assert limits.is_safe(-0.2, 0.1, 0.0) and not limits.is_safe(-0.2, 0.15, 0.0)
    assert limits.clamp(0.1, 0.0, 0.0)[:2] == pytest.approx((-0.030, 0.0), abs=1e-5)


def test_from_params_and_validation():
    assert pb.from_params(lambda n: 0.0) is None
    values = {'play_box.x_min': -0.3, 'play_box.x_max': -0.03, 'play_box.y_min': -0.1,
              'play_box.y_max': 0.1}
    assert pb.from_params(values.get) == pb.PlayBox(-0.3, -0.03, -0.1, 0.1)
    with pytest.raises(ValueError):
        pb.PlayBox(0.1, -0.1, -0.1, 0.1)


def test_live_registration_loads(tmp_path):
    path = tmp_path / 'reg.yaml'
    path.write_text('parent_frame: base_link\nchild_frame: table\ntranslation: [0.2, 0.7, -0.16]\n'
                    'rotation_xyzw: [-0.0118, -0.0057, 0.0056, 0.99990]\n')
    t, q = pb.load_registration(path)
    poly = pb.box_in_base(BOX, t, q)
    assert inside_convex(poly, 0.2 - 0.324, 0.7)


def test_crease_center_uses_the_registered_table_axes():
    point = (-.36, -.017, .001)
    translation = (.265, .701, -.124)
    rotation = (0., 0., math.sin(.48), math.cos(.48))
    measured = pb.table_to_base(point, translation, rotation)
    assert pb.base_to_table(measured, translation, rotation) == pytest.approx(point)


def test_goal_side_diagonals_bound_paths_and_keep_goal_center():
    box = pb.PlayBox(-.345, -.030, -.128, .128, goal_corner_cut=.050)
    poly = pb.box_in_base(box, (0., 0., 0.), (0., 0., 0., 1.))
    assert len(poly) == 6 and pb.signed_area(poly) > 0
    for sign in (-1, 1):
        for x, y, expected in ((-.345, .128, False), (-.325, .104, False),
                               (-.325, .096, True), (-.345, .078, True), (-.030, .128, True)):
            assert box.contains(x, sign*y) == expected
            assert inside_convex(poly, x, sign*y) == expected
    assert box.contains(-.345, 0.)
    assert all(box.contains(*pt) for pt in box.warm_targets((-.325, .090)))
