"""Read the same table-frame striker-center bounds as the arm controller."""

from prediction.puck_physics import CheckedTravelTimes


def configured_play_box(node):
    if not node.declare_parameter('use_play_box', False).value:
        return None
    from ur7e.play_box import from_params
    box = from_params(lambda key: node.declare_parameter(key, 0.0).value)
    if box is None:
        raise ValueError('box defense requires measured play_box bounds')
    return box


def checked_travel_map(msg, box):
    """Decode a prepared map only if every endpoint is inside the current play box."""
    if (msg.header.frame_id != 'table' or not box.contains(msg.origin_x, msg.origin_y) or
            not 0 < len(msg.duration) == len(msg.target_x) == len(msg.target_y) <= 24 or
            not all(box.contains(x, y) for x, y in zip(msg.target_x, msg.target_y))):
        return
    try:
        times = CheckedTravelTimes((msg.origin_x, msg.origin_y), zip(msg.target_x, msg.target_y, msg.duration))
    except ValueError:
        return
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec, times
