"""Inseguimento di un marker: marker_tracker e (con move:=true) marker_mover.

  ros2 launch agricultural_robot tracking.launch.py                 # solo inseguimento
  ros2 launch agricultural_robot tracking.launch.py move:=true      # + cartello in moto (valutazione)
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    params = PathJoinSubstitution([FindPackageShare("agricultural_robot"), "config", "tracking.yaml"])
    move = LaunchConfiguration("move")
    return LaunchDescription([
        DeclareLaunchArgument("move", default_value="true",
                              description="avvia anche marker_mover (cartello in moto)"),
        Node(package="agricultural_robot", executable="marker_tracker.py", name="marker_tracker",
             output="screen", parameters=[params]),
        Node(package="agricultural_robot", executable="marker_mover.py", name="marker_mover",
             output="screen", parameters=[params], condition=IfCondition(move)),
    ])