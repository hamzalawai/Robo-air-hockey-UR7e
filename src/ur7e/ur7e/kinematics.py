"""Fixed-base URDF chain for exact play-path FK using the MoveIt robot description."""

import math

import PyKDL as kdl


class WristChain:
    def __init__(self, model, base, tip, joint_names):
        parents = {j.find('child').get('link'): j for j in model.findall('joint')}
        path = []
        seen = set()
        while tip != base:
            if tip in seen or tip not in parents:
                raise ValueError('no unique wrist chain to the configured base')
            seen.add(tip)
            joint = parents[tip]
            path.append(joint)
            tip = joint.find('parent').get('link')

        def vector(element, key, default):
            raw = default if element is None else element.get(key, default)
            values = tuple(map(float, raw.split()))
            if len(values) != 3 or not all(map(math.isfinite, values)):
                raise ValueError(f'invalid URDF {key}')
            return values

        chain = kdl.Chain()
        self.names = []
        for joint in reversed(path):
            origin = joint.find('origin')
            frame = kdl.Frame(kdl.Rotation.RPY(*vector(origin, 'rpy', '0 0 0')),
                              kdl.Vector(*vector(origin, 'xyz', '0 0 0')))
            kind = joint.get('type')
            name = joint.get('name')
            if kind == 'fixed':
                axis_joint = kdl.Joint(name)
            elif kind in ('revolute', 'continuous') and joint.find('mimic') is None:
                axis = kdl.Vector(*vector(joint.find('axis'), 'xyz', '1 0 0'))
                if abs(axis.Norm() - 1.0) > 1e-6:
                    raise ValueError('expected a unit joint axis')
                axis_joint = kdl.Joint(name, frame.p, frame.M * axis, kdl.Joint.RotAxis)
                self.names.append(name)
            else:
                raise ValueError(f'unsupported wrist joint {name} ({kind})')
            chain.addSegment(kdl.Segment(joint.find('child').get('link'), axis_joint, frame))
        if len(self.names) != len(joint_names) or set(self.names) != set(joint_names):
            raise ValueError('wrist chain differs from the controlled joints')
        self.chain = chain
        self.solver = kdl.ChainFkSolverPos_recursive(chain)

    def pose(self, positions, indices):
        q = kdl.JntArray(len(indices))
        for i, index in enumerate(indices):
            q[i] = positions[index]
        result = kdl.Frame()
        if self.solver.JntToCart(q, result) < 0:
            raise ValueError('wrist FK failed')
        return (result.p.x(), result.p.y(), result.p.z()), result.M.GetQuaternion()
