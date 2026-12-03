#!/usr/bin/env python3
"""Shared serial device detection and LiDAR node builders for launch files."""

import glob
import os
import subprocess

from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ESP32_VIDS = ('1a86', '303a')   # QinHeng CH34x bridge / Espressif native USB
LIDAR_VIDS = ('10c4',)          # Silicon Labs CP210x (RPLidar / USB LiDAR)


def _usb_vid(dev):
    """Returns the lowercase USB vendor ID of a tty node ('' if unknown)."""
    try:
        out = subprocess.check_output(
            ['udevadm', 'info', '-q', 'property', '-n', dev],
            text=True, stderr=subprocess.DEVNULL, timeout=2,
        )
        for line in out.splitlines():
            if line.startswith('ID_VENDOR_ID='):
                return line.split('=', 1)[1].strip().lower()
    except Exception:
        pass
    return ''


def _usable(dev, exclude):
    """True if dev exists and is not the same physical node as exclude (symlinks resolved)."""
    if not os.path.exists(dev):
        return False
    return exclude is None or os.path.realpath(dev) != os.path.realpath(exclude)


def find_esp32_device(exclude=None):
    """Dynamically detects ESP32-S3 serial port across board swaps (never returns the LiDAR port)."""
    if _usable('/dev/robot_esp32', exclude):
        return '/dev/robot_esp32'
    # Anchor to usb-1a86_ prefix and verify VID so a LiDAR serial containing '1a86' in its hex UUID never matches
    for pat in ['/dev/serial/by-id/usb-1a86_*', '/dev/serial/by-id/usb-wch*', '/dev/serial/by-id/usb-Espressif_*', '/dev/serial/by-id/*Single_Serial*']:
        for dev in sorted(glob.glob(pat)):
            if _usable(dev, exclude) and _usb_vid(dev) not in LIDAR_VIDS:
                return dev
    candidates = sorted(glob.glob('/dev/ttyACM*')) + sorted(glob.glob('/dev/ttyUSB*'))
    for dev in candidates:
        if _usable(dev, exclude) and _usb_vid(dev) in ESP32_VIDS:
            return dev
    for dev in candidates:
        if _usable(dev, exclude) and _usb_vid(dev) not in LIDAR_VIDS:
            return dev
    return '/dev/ttyACM0'


def find_lidar_config(exclude=None):
    """Detects LiDAR port, driver ('sllidar' or 'hclidar'), and default baudrate.

    Prioritizes USB RPLiDAR (CP210x / /dev/rplidar / /dev/robot_lidar), falling back
    to the onboard hardware UART (/dev/ttyAML7, etc.) with HCLiDAR when no USB LiDAR
    is connected.
    """
    # 1. Persistent USB udev symlinks (CP210x / RPLiDAR)
    for symlink in ['/dev/rplidar', '/dev/robot_lidar']:
        if _usable(symlink, exclude):
            return symlink, 'sllidar', '460800'

    # 2. Match USB by-id wildcards for Silicon Labs CP210x / RPLiDAR
    for pat in ['/dev/serial/by-id/*RPLIDAR*', '/dev/serial/by-id/*rplidar*', '/dev/serial/by-id/usb-Silicon_Labs_*', '/dev/serial/by-id/*CP210*']:
        for dev in sorted(glob.glob(pat)):
            if _usable(dev, exclude) and _usb_vid(dev) not in ESP32_VIDS:
                return dev, 'sllidar', '460800'

    # 3. Direct ttyUSB* with Silicon Labs VID (10c4)
    candidates = sorted(glob.glob('/dev/ttyUSB*'))
    for dev in candidates:
        if _usable(dev, exclude) and _usb_vid(dev) in LIDAR_VIDS:
            return dev, 'sllidar', '460800'

    # 4. Fallback: Onboard hardware UART (e.g. CON2 header UART_B on BPI-CM4IO is /dev/ttyAML7)
    for tty_hw in ['/dev/ttyAML7', '/dev/ttyAML1', '/dev/ttyAML6', '/dev/ttyS1', '/dev/ttyS2']:
        if _usable(tty_hw, exclude):
            return tty_hw, 'hclidar', '115200'

    # 5. Any remaining non-ESP32 USB serial bridge
    for dev in candidates:
        if _usable(dev, exclude) and _usb_vid(dev) not in ESP32_VIDS:
            return dev, 'hclidar', '115200'

    fallback = '/dev/ttyAML7' if os.path.exists('/dev/ttyAML7') else (
        '/dev/ttyAML1' if os.path.exists('/dev/ttyAML1') else '/dev/ttyUSB0'
    )
    return fallback, 'hclidar', '115200'


def find_lidar_device(exclude=None):
    """Returns only the detected LiDAR serial port."""
    return find_lidar_config(exclude=exclude)[0]


def make_lidar_nodes():
    """Creates conditional HCLiDAR and RPLiDAR (sllidar_ros2) nodes selected by lidar_driver."""
    lidar_driver = LaunchConfiguration('lidar_driver')

    hclidar_node = Node(
        package='hclidar_driver_ros2',
        executable='hclidar_driver_ros2_node',
        name='hclidar_driver_ros2_node',
        condition=IfCondition(PythonExpression(["'", lidar_driver, "' == 'hclidar'"])),
        parameters=[{
            'port': LaunchConfiguration('lidar_port'),
            'baudrate': ParameterValue(LaunchConfiguration('lidar_baudrate'), value_type=int),
            'lidar_model': LaunchConfiguration('lidar_model'),
            'frame_id': 'laser',
            'range_min': ParameterValue(LaunchConfiguration('lidar_range_min'), value_type=float),
            'range_max': 8.0,
        }],
        output='screen',
    )

    sllidar_node = Node(
        package='sllidar_ros2',
        executable='sllidar_node',
        name='sllidar_node',
        condition=IfCondition(PythonExpression(["'", lidar_driver, "' == 'sllidar'"])),
        parameters=[{
            'channel_type': 'serial',
            'serial_port': LaunchConfiguration('lidar_port'),
            'serial_baudrate': ParameterValue(LaunchConfiguration('lidar_baudrate'), value_type=int),
            'frame_id': 'laser',
            'inverted': False,
            'angle_compensate': True,
            'scan_mode': LaunchConfiguration('scan_mode'),
        }],
        output='screen',
    )

    return [hclidar_node, sllidar_node]
