import math
from xml.etree import ElementTree

import pytest

pytest.importorskip('PyKDL')
from ur7e.kinematics import WristChain


def test_urdf_chain_uses_fixed_offsets_local_axes_and_joint_name_order():
    robot = ElementTree.fromstring("""<robot name="fixture">
      <joint name="pan" type="continuous"><parent link="base"/><child link="a"/>
        <origin xyz=".1 0 0"/><axis xyz="0 0 1"/></joint>
      <joint name="tilt" type="revolute"><parent link="a"/><child link="b"/>
        <origin xyz=".2 0 0" rpy="0 0 1.5707963267948966"/><axis xyz="0 1 0"/></joint>
      <joint name="tool" type="fixed"><parent link="b"/><child link="tip"/>
        <origin xyz=".3 0 0"/></joint></robot>""")
    chain = WristChain(robot, 'base', 'tip', ['tilt', 'pan'])
    xyz, q = chain.pose([0., 0.], [1, 0])
    assert xyz == pytest.approx((.3, .3, 0.))
    assert abs(q[2]) == pytest.approx(math.sqrt(.5))
    xyz, _ = chain.pose([math.pi / 2, math.pi / 2], [1, 0])
    assert xyz == pytest.approx((.1, .2, -.3))
    with pytest.raises(ValueError):
        WristChain(robot, 'base', 'tip', ['pan'])
