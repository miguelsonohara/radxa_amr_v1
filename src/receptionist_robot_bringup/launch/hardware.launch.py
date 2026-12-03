#!/usr/bin/env python3

"""
hardware.launch.py - Hardware drivers only for the Receptionist Robot.
Author: Senior Robotics Engineer

This launch file starts:
1. Micro-ROS Agent: Communicates with ESP32 (shares /odom, /tf, and receives /cmd_vel).
# 2. Lidar Node (sllidar_ros2): Pulls scan points from RPLidar and publishes to /scan.
# 2. Lidar Node (hclidar_driver_ros2): Pulls scan points from HCLiDAR and publishes to /scan.
3. Robot State Publisher: Parses Xacro URDF and publishes static transforms.
"""

import os
import sys
import xacro
from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

_LAUNCH_DIR = os.path.dirname(os.path.realpath(__file__))
if _LAUNCH_DIR not in sys.path:
    sys.path.insert(0, _LAUNCH_DIR)

from _device_helpers import find_esp32_device, find_lidar_config, make_lidar_nodes


def generate_launch_description():
    # 1. Package Paths & Configuration File Locators
    description_dir = get_package_share_directory('receptionist_robot_description')
    
    # Locate and process URDF Xacro file using the xacro library
    xacro_file = os.path.join(description_dir, 'urdf', 'receptionist_robot.urdf.xacro')
    robot_description_xml = xacro.process_file(xacro_file).toxml()

    default_esp32_port = find_esp32_device()
    default_lidar_port, default_lidar_driver, default_lidar_baudrate = find_lidar_config(exclude=default_esp32_port)

    # 2. Launch Arguments (Declared for easy runtime customization)
    declare_use_sim_time = DeclareLaunchArgument(
        'use_sim_time',
        default_value='false',
        description='Use simulation (clock) time if true'
    )

    declare_serial_port = DeclareLaunchArgument(
        'serial_port',
        default_value=default_esp32_port,
        description='Serial port for the micro-ROS Agent connection to ESP32 (auto-detected)'
    )

    declare_serial_baudrate = DeclareLaunchArgument(
        'serial_baudrate',
        default_value='921600',
        description='Baudrate of the micro-ROS Agent connection (e.g. 115200 or 921600)'
    )

    declare_lidar_port = DeclareLaunchArgument(
        'lidar_port',
        default_value=default_lidar_port,
        description='Serial port for the LiDAR sensor (auto-detected)'
    )

    declare_lidar_baudrate = DeclareLaunchArgument(
        'lidar_baudrate',
        default_value=default_lidar_baudrate,
        description='Baudrate for HCLiDAR (115200) or RPLidar (460800)'
    )

    declare_lidar_driver = DeclareLaunchArgument(
        'lidar_driver',
        default_value=default_lidar_driver,
        description='LiDAR driver to launch: sllidar (RPLiDAR USB) or hclidar (UART fallback)'
    )

    declare_scan_mode = DeclareLaunchArgument(
        'scan_mode',
        default_value='Standard',
        description='Scan mode for RPLidar C1 (Standard or Dense)'
    )

    declare_lidar_model = DeclareLaunchArgument(
        'lidar_model',
        default_value='X2E',
        description='Model of the HCLiDAR sensor (X2E for 3kHz Camsense X2/X2M, or X1/X2M)'
    )

    declare_lidar_range_min = DeclareLaunchArgument(
        'lidar_range_min',
        default_value='0.36',
        description='Minimum range (m) for LiDAR to ignore chassis self-reflections inside robot_radius'
    )

    # 3. Node Declarations
    micro_ros_agent_node = Node(
        package='micro_ros_agent',
        executable='micro_ros_agent',
        name='micro_ros_agent',
        arguments=['serial', '--dev', LaunchConfiguration('serial_port'), '-b', LaunchConfiguration('serial_baudrate')],
        output='screen'
    )

    # Lidar Nodes: Auto-select RPLiDAR USB (sllidar_ros2) or UART HCLiDAR fallback
    lidar_nodes = make_lidar_nodes()

    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'use_sim_time': LaunchConfiguration('use_sim_time'),
            'robot_description': robot_description_xml
        }]
    )

    # 4. Assemble Launch Description
    ld = LaunchDescription()
    
    ld.add_action(declare_use_sim_time)
    ld.add_action(declare_serial_port)
    ld.add_action(declare_serial_baudrate)
    ld.add_action(declare_lidar_port)
    ld.add_action(declare_lidar_baudrate)
    ld.add_action(declare_lidar_driver)
    ld.add_action(declare_scan_mode)
    ld.add_action(declare_lidar_model)
    ld.add_action(declare_lidar_range_min)
    
    ld.add_action(LogInfo(msg=[
        '[hardware] LiDAR auto-select: driver=', LaunchConfiguration('lidar_driver'),
        ' port=', LaunchConfiguration('lidar_port'),
        ' baud=', LaunchConfiguration('lidar_baudrate'),
    ]))
    ld.add_action(micro_ros_agent_node)
    for ln in lidar_nodes:
        ld.add_action(ln)
    ld.add_action(robot_state_publisher_node)

    return ld
