#!/bin/bash
# usage: HFAI_ROS_ENV=/path/to/env test_flight.sh WORLD.sdf [NODE.py]   (flight test of the quadrotor model)
HERE=$(cd "$(dirname "$0")" && pwd); cd $HERE
source $HERE/activate_env.sh "${HFAI_ROS_ENV:?set HFAI_ROS_ENV to the prefix made by install_env.py}" > /dev/null 2>&1
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST GZ_PARTITION=tf
gz sim -s -v 1 worlds/$1 > logs/tf_gz.log 2>&1 & GZ=$!
sleep 3
ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:=$HERE/bridge.yaml > logs/tf_br.log 2>&1 & BR=$!
sleep 2
(sleep 6; gz service -s /world/maritime/control --reqtype gz.msgs.WorldControl --reptype gz.msgs.Boolean --timeout 5000 --req "pause: false") &
export PYTHONPATH=$HERE/nodes:$PYTHONPATH
timeout 300 python nodes/${2:-test_flight.py}
kill $BR $GZ; sleep 1; kill -9 $BR $GZ 2>/dev/null
