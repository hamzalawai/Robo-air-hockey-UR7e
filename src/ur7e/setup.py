from glob import glob

from setuptools import find_packages, setup

package_name = 'ur7e'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml') + glob('config/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='EE106A Team',
    maintainer_email='todo@todo.todo',
    description='Part 3: move the UR7e so the paddle reaches the requested table position.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'arm_controller_node = ur7e.arm_controller_node:main',
            'adjust_height = ur7e.adjust_height:main',
            'move_to_point = ur7e.move_to_point:main',
            'home_arm = ur7e.home_arm:main',
            'gripper_tuner = ur7e.gripper_tuner:main',
            'striker_detector_node = ur7e.striker_detector_node:main',
            'pick_striker = ur7e.pick_striker:main',
            'table_boundary = ur7e.table_boundary_cli:main',
            'slide_y = ur7e.slide_y:main',
            'play_box_markers = ur7e.play_box_markers:main',
            'wrist_camera_tf = ur7e.wrist_camera_tf:main',
        ],
    },
)
