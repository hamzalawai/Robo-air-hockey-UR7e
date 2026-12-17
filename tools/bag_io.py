"""Read selected messages from a recorded ROS 2 bag."""

from pathlib import Path

import yaml


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def read_messages(path, topics):
    from rclpy.serialization import deserialize_message
    from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
    from rosidl_runtime_py.utilities import get_message

    path = Path(path)
    metadata = yaml.safe_load((path / 'metadata.yaml').read_text(encoding='utf-8'))
    storage = metadata['rosbag2_bagfile_information']['storage_identifier']
    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(path), storage_id=storage), ConverterOptions('', ''))
    message_types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()
                     if t.name in topics}
    while reader.has_next():
        topic, raw, timestamp = reader.read_next()
        if topic in message_types:
            yield topic, deserialize_message(raw, message_types[topic]), timestamp
