#!/bin/bash
# usage: HFAI_ROS_ENV=/path/to/env run_sitl.sh METHOD SEED EPOCHS RTF NUAV
METHOD=$1; SEED=$2; EPOCHS=${3:-30}; RTF=${4:-6}; NUAV=${5:-3}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$HERE/logs/${METHOD}_s${SEED}
rm -rf $OUT; mkdir -p $OUT
cd $HERE
python3 make_world.py $NUAV $RTF > /dev/null
WORLD=$OUT/world.sdf
cp worlds/maritime_${NUAV}uav.sdf $WORLD
source $HERE/activate_env.sh "${HFAI_ROS_ENV:?set HFAI_ROS_ENV to the prefix made by install_env.py}" > /dev/null 2>&1
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=$((10 + (SEED * 7 + ${#METHOD} * 3) % 90))
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export HFAI_METHOD=$METHOD HFAI_SEED=$SEED HFAI_EPOCHS=$EPOCHS HFAI_NUAV=$NUAV HFAI_OUT=$OUT
export PYTHONPATH=$HERE/nodes:$PYTHONPATH
export GZ_PARTITION=sitl_${METHOD}_${SEED}
setsid gz sim -s -v 1 $WORLD > $OUT/gz.log 2>&1 &
GZ=$!
sleep 3
setsid ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:=$HERE/bridge.yaml > $OUT/bridge.log 2>&1 &
BR=$!
sleep 2
setsid python nodes/ship_node.py > $OUT/ship.log 2>&1 &
SH=$!
PIDS=""
for ((u=0; u<NUAV; u++)); do setsid python nodes/uav_node.py $u > $OUT/uav$u.log 2>&1 & PIDS="$PIDS $!"; done
sleep 8
gz service -s /world/maritime/control --reqtype gz.msgs.WorldControl --reptype gz.msgs.Boolean --timeout 5000 --req 'pause: false' > /dev/null
(sleep 20; ros2 node list > $OUT/nodes.txt 2>/dev/null; ros2 topic list -t > $OUT/topics.txt 2>/dev/null) &
START=$(date +%s)
while kill -0 $SH 2>/dev/null; do
  sleep 5
  if [ $(( $(date +%s) - START )) -gt 3600 ]; then echo TIMEOUT >> $OUT/ship.log; break; fi
  if ! kill -0 $GZ 2>/dev/null; then echo GZ_DIED >> $OUT/ship.log; break; fi
done
sleep 4
# terminate only this run's process groups
for P in $PIDS $BR $GZ $SH; do kill -TERM -- -$P 2>/dev/null; done
sleep 2
for P in $PIDS $BR $GZ $SH; do kill -KILL -- -$P 2>/dev/null; done
echo "done $METHOD $SEED $(( $(date +%s) - START ))s"
