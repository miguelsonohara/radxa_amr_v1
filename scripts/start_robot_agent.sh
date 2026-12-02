#!/bin/bash
# Wrapper script to launch robot_agent.py with full ROS 2 Jazzy environment.
# Do not use `set -u`: /opt/ros/jazzy/setup.bash references unset AMENT_* vars.

export HOME=/home/rctrobot
export USER=rctrobot
cd "$HOME/radxa_amr_v1"

source /opt/ros/jazzy/setup.bash
source "$HOME/radxa_amr_v1/install/setup.bash"
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
export ROS_DOMAIN_ID=0
unset ROS_LOCALHOST_ONLY
unset ROS_STATIC_PEERS

exec /usr/bin/python3 -u "$HOME/radxa_amr_v1/scripts/robot_agent.py"
