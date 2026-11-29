from setuptools import setup

setup(
    name='osp_project', version='0.1.0', packages=['osp_project'],
    package_dir={'osp_project': 'src'},
    data_files=[
        ('share/ament_index/resource_index/packages', ['resources/osp_project']),
        ('share/osp_project', ['package.xml', 'README.md']),
        ('share/osp_project/resources', ['resources/mission.yaml', 'resources/mission_r14_candidate.yaml',
         'resources/mission_r32_hardware.yaml', 'resources/navigate_to_pose_replan.xml',
         'resources/mission.launch.py', 'resources/mission.rviz', 'resources/simulation.launch.py',
         'resources/simulation.yaml', 'resources/demo_simulation.yaml', 'resources/demo_mixed_simulation.yaml',
         'resources/demo_boxes_walls.yaml', 'resources/demo_chairs.yaml',
         'resources/demo_nochairs_control.yaml', 'resources/demo_sidewalls_column.yaml']),
    ],
    install_requires=['setuptools', 'numpy', 'scipy', 'PyYAML'],
    zip_safe=True, maintainer='OSP Team', maintainer_email='osp@example.com',
    description='Model-free TurtleBot4 exploration and ArUco mapping',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'perception = osp_project.perception:main',
        'mission = osp_project.mission:main',
        'recorder = osp_project.recorder:main',
        'generate_sim = osp_project.sim_world:main',
        'origin_anchor = osp_project.origin:main',
        'depth_obstacles = osp_project.depth_obstacles:main',
        'navigation_map = osp_project.navigation_map:main',
    ]},
)
