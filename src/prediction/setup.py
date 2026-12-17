from setuptools import find_packages, setup

package_name = 'prediction'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='EE106A Team',
    maintainer_email='todo@todo.todo',
    description='Part 2: predict where the puck crosses the defense line and choose a paddle target.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'trajectory_predictor_node = prediction.trajectory_predictor_node:main',
            'intercept_planner_node = prediction.intercept_planner_node:main',
            'demo_source = prediction.demo_source:main',
        ],
    },
)
