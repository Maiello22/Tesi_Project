"""Inseguimento di un marker: marker_tracker e (con move:=true) marker_mover.

  ros2 launch agricultural_robot tracking.launch.py                 # tracker + guard + cartello in moto
  ros2 launch agricultural_robot tracking.launch.py move:=false     # senza cartello in moto
  ros2 launch agricultural_robot tracking.launch.py guard:=false    # senza controlli di sicurezza (solo prove)

Il guard sta tra il tracker e il CLIK: marker_tracker -> /tracker/target -> tracking_guard -> /clik/track_pose.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    params = PathJoinSubstitution([FindPackageShare("agricultural_robot"), "config", "tracking.yaml"])
    move = LaunchConfiguration("move")
    guard = LaunchConfiguration("guard")
    # senza guard il tracker pubblica direttamente al CLIK
    track_topic = PythonExpression(["'/tracker/target' if '", guard, "' == 'true' else '/clik/track_pose'"])
    return LaunchDescription([
        DeclareLaunchArgument("move", default_value="true",
                              description="avvia anche marker_mover (cartello in moto)"),
        DeclareLaunchArgument("guard", default_value="true",
                              description="avvia tracking_guard (controlli di portata, singolarita', collisioni, ramo)"),
        Node(package="agricultural_robot", executable="marker_tracker.py", name="marker_tracker",
             output="screen", parameters=[params, {"track_topic": track_topic}]),
        Node(package="agricultural_robot", executable="tracking_guard.py", name="tracking_guard",
             output="screen", parameters=[params], condition=IfCondition(guard)),
        Node(package="agricultural_robot", executable="marker_mover.py", name="marker_mover",
             output="screen", parameters=[params], condition=IfCondition(move)),
    ])