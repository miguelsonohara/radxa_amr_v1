#!/usr/bin/env python3

"""
bringup.launch.py - Main launch file for the Receptionist Robot host stack.
Author: Senior Robotics Engineer

This launch file starts:
1. Micro-ROS Agent: Communicates with ESP32 (shares /odom, /tf, and receives /cmd_vel).
# 2. Lidar Node (sllidar_ros2): Pulls scan points from RPLidar and publishes to /scan.
# 2. Lidar Node (hclidar_driver_ros2): Pulls scan points from HCLiDAR and publishes to /scan.
3. Robot State Publisher: Parses Xacro URDF and publishes static transforms.
4. SLAM Toolbox: Builds map dynamically and publishes map->odom transform.
5. Nav2 Stack: Standard path planning and local control, utilizing custom costmaps.
"""

import glob
import os
import subprocess
import sys
import xacro
from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

_LAUNCH_DIR = os.path.dirname(os.path.realpath(__file__))
if _LAUNCH_DIR not in sys.path:
    sys.path.insert(0, _LAUNCH_DIR)

from _device_helpers import find_esp32_device, find_lidar_config, make_lidar_nodes


def _is_usb_capture_cam(dev):
    """True only for real USB V4L2 capture cameras (skips Amlogic meson-vdec /dev/video0)."""
    if not os.path.exists(dev):
        return False
    try:
        out = subprocess.check_output(['udevadm', 'info', '-q', 'property', '-n', dev],
                                      text=True, stderr=subprocess.DEVNULL, timeout=2)
        return ('ID_BUS=usb' in out.splitlines()) and (':capture:' in out)
    except Exception:
        return False


def find_camera_device():
    """Returns canonical (device_path, found_bool) for a connected USB V4L2 capture camera.
    Resolves symlinks (e.g. /dev/v4l/by-id/* -> /dev/video1) because ros-jazzy usb_cam
    mangles relative symlink targets into invalid paths like /dev/../../video1.
    """
    if _is_usb_capture_cam('/dev/my_camera'):
        return os.path.realpath('/dev/my_camera'), True
    for dev in sorted(glob.glob('/dev/v4l/by-id/*-index0')):
        if os.path.exists(dev):
            real_dev = os.path.realpath(dev)
            if _is_usb_capture_cam(real_dev):
                return real_dev, True
    for dev in sorted(glob.glob('/dev/video*')):
        if _is_usb_capture_cam(dev):
            return dev, True
    return '/dev/video0', False


def select_camera_pixel_format(dev, found):
    """Selects 'mjpeg2rgb' when MJPG is supported, else 'yuyv2rgb'.

    Root cause: ros-jazzy-usb-cam's RAW_MJPEG sets requires_conversion=false and
    labels AV_PIX_FMT_YUV422P as 'yuv422', causing zeroed/unconverted YUV422
    buffers (BGR=[0,135,0] solid green canvas). 'mjpeg2rgb' keeps compressed
    MJPG over USB 2.0 (~30 KB/frame) while publishing valid rgb8 over local
    ROS 2 Shared Memory.
    """
    if not found or not os.path.exists(dev):
        return 'mjpeg2rgb'
    try:
        out = subprocess.check_output(
            ['v4l2-ctl', '--device', dev, '--list-formats'],
            text=True, stderr=subprocess.DEVNULL, timeout=2
        )
        if 'MJPG' in out:
            return 'mjpeg2rgb'
        if 'YUYV' in out:
            return 'yuyv2rgb'
    except Exception:
        pass
    return 'mjpeg2rgb'


def generate_launch_description():
    # --------------------------------------------------------------------------
    # 1. Package Paths & Configuration File Locators
    # --------------------------------------------------------------------------
    description_dir = get_package_share_directory('receptionist_robot_description')
    bringup_dir = get_package_share_directory('receptionist_robot_bringup')
    
    # Locate our custom parameter files
    slam_params_path = os.path.join(bringup_dir, 'config', 'slam_toolbox_params.yaml')
    nav2_params_path = os.path.join(bringup_dir, 'config', 'nav2_params.yaml')
    ekf_params_path = os.path.join(bringup_dir, 'config', 'ekf.yaml')
    
    # Locate navigation bringup launch file from nav2_bringup package
    nav2_launch_path = os.path.join(get_package_share_directory('nav2_bringup'), 'launch', 'navigation_launch.py')
    
    # Locate SLAM Toolbox launch file from slam_toolbox package
    slam_launch_path = os.path.join(get_package_share_directory('slam_toolbox'), 'launch', 'online_async_launch.py')
    
    # Locate and process URDF Xacro file using the xacro library
    xacro_file = os.path.join(description_dir, 'urdf', 'receptionist_robot.urdf.xacro')
    robot_description_xml = xacro.process_file(xacro_file).toxml()

    # --------------------------------------------------------------------------
    # 2. Launch Arguments (Declared for easy runtime customization)
    # --------------------------------------------------------------------------
    default_esp32_port = find_esp32_device()
    default_lidar_port, default_lidar_driver, default_lidar_baudrate = find_lidar_config(exclude=default_esp32_port)
    default_cam_port, has_usb_cam = find_camera_device()
    default_cam_pixel_format = select_camera_pixel_format(default_cam_port, has_usb_cam)
    
    # Use Simulation Time: Set to 'true' if running inside Gazebo/Webots, 
    # but 'false' when running on the actual Radxa and ESP32 hardware.
    declare_use_sim_time = DeclareLaunchArgument(
        'use_sim_time',
        default_value='false',
        description='Use simulation (clock) time if true'
    )

    # Micro-ROS Serial Port: The serial interface connecting the Radxa to the ESP32.
    # Typically '/dev/ttyACM0' (USB OTG/direct) or '/dev/ttyUSB0' (UART converter).
    declare_serial_port = DeclareLaunchArgument(
        'serial_port',
        default_value=default_esp32_port,
        description='Serial port for the micro-ROS Agent connection to ESP32 (auto-detected)'
    )

    # Micro-ROS Baudrate: Baud rate of the serial connection to the ESP32.
    # Must match the baudrate configured in the ESP32 micro-ROS firmware.
    declare_serial_baudrate = DeclareLaunchArgument(
        'serial_baudrate',
        default_value='921600',
        description='Baudrate of the micro-ROS Agent connection (e.g. 115200 or 921600)'
    )

    # Lidar Serial Port: The interface where LiDAR is plugged in.
    # Usually '/dev/ttyUSB0'.
    declare_lidar_port = DeclareLaunchArgument(
        'lidar_port',
        default_value=default_lidar_port,
        description='Serial port for the LiDAR sensor (auto-detected)'
    )

    # Lidar Baudrate: Speed of communication with LiDAR (115200 for HCLiDAR X2M, 460800 for RPLidar C1).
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
        default_value='0.20',
        description='Minimum range (m) for LiDAR to ignore chassis self-reflections (just outside 0.18m chassis)'
    )

    declare_camera_device = DeclareLaunchArgument(
        'camera_device',
        default_value=default_cam_port,
        description='Video device path for usb_cam (auto-detected)'
    )

    declare_camera_pixel_format = DeclareLaunchArgument(
        'camera_pixel_format',
        default_value=default_cam_pixel_format,
        description='usb_cam pixel format (mjpeg2rgb for USB MJPG + valid rgb8 SHM output, or yuyv2rgb)'
    )

    declare_enable_camera = DeclareLaunchArgument(
        'enable_camera',
        default_value='true' if has_usb_cam else 'false',
        description='Enable usb_cam and yolov11_pose_detector (auto-disabled if no USB camera connected)'
    )

    declare_enable_keepout = DeclareLaunchArgument(
        'enable_keepout',
        default_value='false',
        description='Enable Nav2 keepout costmap filters (default: false)'
    )

    declare_enable_wifi_receiver = DeclareLaunchArgument(
        'enable_wifi_receiver',
        default_value='false',
        description='Enable standalone wifi_receiver_node on port 5001 (default: false, handled by robot_agent.service)'
    )

    # --------------------------------------------------------------------------
    # 3. Node Declarations
    # --------------------------------------------------------------------------

    # A. Micro-ROS Agent Node
    # Runs the serial agent on the host to bridge low-level motor controllers on ESP32.
    # Communicates over serial using the defined port and baudrate.
    micro_ros_agent_node = Node(
        package='micro_ros_agent',
        executable='micro_ros_agent',
        name='micro_ros_agent',
        arguments=['serial', '--dev', LaunchConfiguration('serial_port'), '-b', LaunchConfiguration('serial_baudrate')],
        output='screen'
    )

    # B. Lidar Nodes: Auto-select RPLiDAR USB (sllidar_ros2) or UART HCLiDAR fallback
    lidar_nodes = make_lidar_nodes()

    # C. Robot State Publisher Node
    # Publishes static TFs (e.g. base_link -> laser, base_link -> wheels) 
    # to the central `/tf` system, based on the processed Xacro XML.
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
    # D. Robot Localization Node (EKF Filter)
    # Fuses raw wheel odometry (/odom) and IMU (/imu) into /odom/filtered, publishing odom -> base_link TF.
    robot_localization_node = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_filter_node',
        output='screen',
        parameters=[ekf_params_path, {'use_sim_time': LaunchConfiguration('use_sim_time')}],
        remappings=[('/odometry/filtered', '/odom/filtered')]
    )

    # D2. Curved Dock Detector Node (32cm rear arc perception via HCLiDAR /scan)
    arc_dock_detector_node = Node(
        package='arc_dock_detector',
        executable='arc_dock_detector_node',
        name='arc_dock_detector',
        output='screen'
    )

    # G. USB Camera Node (Auto-skipped when enable_camera:=false)
    usb_cam_node = Node(
        package='usb_cam',
        executable='usb_cam_node_exe',
        name='usb_cam',
        respawn=True,
        respawn_delay=2.0,
        condition=IfCondition(LaunchConfiguration('enable_camera')),
        parameters=[{
            'video_device': LaunchConfiguration('camera_device'),
            'image_width': 640,
            'image_height': 480,
            'framerate': 15.0,
            'pixel_format': LaunchConfiguration('camera_pixel_format'),
            'io_method': 'mmap'
        }],
        output='screen'
    )

    # H. YOLOv11 Pose Detector Node (Auto-skipped when enable_camera:=false)
    yolo_pose_node = Node(
        package='yolov11_pose_detector',
        executable='pose_detector_node',
        name='yolov11_pose_detector',
        condition=IfCondition(LaunchConfiguration('enable_camera')),
        output='screen'
    )

    # I. Nav2 Keepout Filter Nodes (Restricted Stair/Hole Zones - Set false by default)
    ws_dir = os.path.expanduser('~/radxa_amr_v1')
    mask_yaml_file = os.path.join(ws_dir, 'map', 'keepout_mask.yaml')
    
    filter_mask_server_node = Node(
        package='nav2_map_server',
        executable='map_server',
        name='filter_mask_server',
        output='screen',
        condition=IfCondition(LaunchConfiguration('enable_keepout')),
        parameters=[{
            'use_sim_time': LaunchConfiguration('use_sim_time'),
            'yaml_filename': mask_yaml_file,
            'topic_name': '/keepout_filter_mask',
            'frame_id': 'map'
        }]
    )

    costmap_filter_info_server_node = Node(
        package='nav2_map_server',
        executable='costmap_filter_info_server',
        name='costmap_filter_info_server',
        output='screen',
        condition=IfCondition(LaunchConfiguration('enable_keepout')),
        parameters=[{
            'use_sim_time': LaunchConfiguration('use_sim_time'),
            'type': 0,
            'filter_info_topic': '/costmap_filter_info',
            'mask_topic': '/keepout_filter_mask',
            'base_service_name': '/costmap_filter_info'
        }]
    )

    costmap_filter_lifecycle_manager_node = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_costmap_filters',
        output='screen',
        condition=IfCondition(LaunchConfiguration('enable_keepout')),
        parameters=[{
            'use_sim_time': LaunchConfiguration('use_sim_time'),
            'autostart': True,
            'node_names': ['filter_mask_server', 'costmap_filter_info_server']
        }]
    )

    # J. Wi-Fi Credentials Receiver Node (Disabled by default; robot_agent.py handles port 5001)
    wifi_receiver_node = Node(
        package='wifi_receiver',
        executable='wifi_receiver_node',
        name='wifi_receiver_node',
        condition=IfCondition(LaunchConfiguration('enable_wifi_receiver')),
        output='screen'
    )

    # --------------------------------------------------------------------------
    # 4. Included Launch Files (SLAM Toolbox & Nav2 Navigation)
    # --------------------------------------------------------------------------

    # E. SLAM Toolbox Node
    # Runs the online async mapping node. Generates `/map` and publishes map->odom TF.
    # Leverages our custom annotated parameters file.
    slam_toolbox_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(slam_launch_path),
        launch_arguments={
            'slam_params_file': slam_params_path,
            'params_file': slam_params_path,
            'use_sim_time': LaunchConfiguration('use_sim_time')
        }.items()
    )

    # F. Nav2 Stack (Composed inside a single isolated container for ARM zero-copy IPC)
    nav2_container_node = Node(
        name='nav2_container',
        package='rclcpp_components',
        executable='component_container_isolated',
        parameters=[nav2_params_path, {'autostart': True}],
        remappings=[('/tf', 'tf'), ('/tf_static', 'tf_static')],
        output='screen',
    )

    nav2_navigation_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(nav2_launch_path),
        launch_arguments={
            'params_file': nav2_params_path,
            'use_sim_time': LaunchConfiguration('use_sim_time'),
            'use_composition': 'True',
            'container_name': 'nav2_container',
            'autostart': 'true'
        }.items()
    )

    # --------------------------------------------------------------------------
    # 5. Assemble Launch Description
    # --------------------------------------------------------------------------
    ld = LaunchDescription()
    
    # Add Arguments
    ld.add_action(declare_use_sim_time)
    ld.add_action(declare_serial_port)
    ld.add_action(declare_serial_baudrate)
    ld.add_action(declare_lidar_port)
    ld.add_action(declare_lidar_baudrate)
    ld.add_action(declare_lidar_driver)
    ld.add_action(declare_scan_mode)
    ld.add_action(declare_lidar_model)
    ld.add_action(declare_lidar_range_min)
    ld.add_action(declare_camera_device)
    ld.add_action(declare_camera_pixel_format)
    ld.add_action(declare_enable_camera)
    ld.add_action(declare_enable_keepout)
    ld.add_action(declare_enable_wifi_receiver)
    
    # Add Core Driver & Hardware Nodes Immediately
    ld.add_action(LogInfo(msg=[
        '[bringup] LiDAR auto-select: driver=', LaunchConfiguration('lidar_driver'),
        ' port=', LaunchConfiguration('lidar_port'),
        ' baud=', LaunchConfiguration('lidar_baudrate'),
    ]))
    ld.add_action(micro_ros_agent_node)
    for ln in lidar_nodes:
        ld.add_action(ln)
    ld.add_action(robot_state_publisher_node)
    ld.add_action(robot_localization_node)
    ld.add_action(arc_dock_detector_node)
    ld.add_action(usb_cam_node)
    ld.add_action(filter_mask_server_node)
    ld.add_action(costmap_filter_info_server_node)
    ld.add_action(costmap_filter_lifecycle_manager_node)
    ld.add_action(wifi_receiver_node)
    ld.add_action(slam_toolbox_launch)
    
    # Delayed Startup (4 seconds) for Nav2 & Perception to allow TF trees to stabilize
    delayed_nav2_and_perception = TimerAction(
        period=4.0,
        actions=[
            yolo_pose_node,
            nav2_container_node,
            nav2_navigation_launch
        ]
    )
    ld.add_action(delayed_nav2_and_perception)

    return ld

