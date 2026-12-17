from setuptools import find_packages, setup

package_name = 'vision'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Lens calibration of the overhead webcam (1920x1080), so launch files can find it
        # in the installed share/ too. camera_pose.yaml is per-setup and is NOT installed.
        ('share/' + package_name + '/calibration', ['calibration/intrinsics.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='EE106A Team',
    maintainer_email='todo@todo.todo',
    description='Part 1: camera calibration and puck detection/tracking.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'calibration_node = vision.calibration_node:main',
            'puck_tracker_node = vision.puck_tracker_node:main',
            'table_to_base_calibrator = vision.table_to_base_calibrator:main',
            'usb_camera_node = vision.usb_camera_node:main',
            'check_camera = vision.check_camera:main',
            'table_to_base_aruco = vision.table_to_base_aruco:main',
        ],
    },
)
