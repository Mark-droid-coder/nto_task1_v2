from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='irs_solution',
            executable='navigator_node',
            name='participant_navigator',
            parameters=[{'use_sim_time': True}],
            output='screen',
        ),
    ])
