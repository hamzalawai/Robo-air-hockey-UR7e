"""Repeat known direct, bank, and lost observations for the no-hardware launch."""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from airhockey_msgs.msg import PuckState

from prediction.puck_physics import State, Table, propagate


class DemoSource(Node):
    def __init__(self):
        super().__init__('demo_source')
        self.table = Table(*(self.declare_parameter(name, 0.0).value for name in
                             ('table_length', 'table_width', 'puck_radius')))
        self.line = self.declare_parameter('defense_line_x', -0.26).value
        self.publisher = self.create_publisher(
            PuckState, '/vision/puck_state',
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.start_ns = self.get_clock().now().nanoseconds
        self.last_case = None
        self.create_timer(1 / 60, self.publish)

    def publish(self):
        now = self.get_clock().now()
        elapsed = (now.nanoseconds - self.start_ns) * 1e-9
        case = int(elapsed / 2) % 3
        age = elapsed % 2
        if case != self.last_case:
            self.get_logger().info(('Direct shot', 'Bank shot', 'Lost puck')[case])
            self.last_case = case
        start_x = min(0.20, self.table.length / 2 - self.table.puck_radius)
        shot = State(start_x, 0.0, -0.40, 0.0)
        if case == 1:
            shot = State(start_x, 0.68 * self.table.side_wall, -0.40, 0.18)
        msg = PuckState()
        msg.header.frame_id, msg.header.stamp = 'table', now.to_msg()
        if case != 2 and shot.x + age * shot.vx > self.line:
            state, _, _ = propagate(shot, age, self.table)
            msg.x, msg.y, msg.vx, msg.vy = state.x, state.y, state.vx, state.vy
            msg.status = PuckState.STATUS_TRACKING
            msg.covariance = [4e-6, 0.0, 0.0, 0.0, 0.0, 4e-6, 0.0, 0.0,
                              0.0, 0.0, 1e-4, 0.0, 0.0, 0.0, 0.0, 1e-4]
        self.publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = DemoSource()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
