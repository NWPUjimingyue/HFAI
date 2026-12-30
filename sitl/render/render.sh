#!/bin/bash
# usage: HFAI_ROS_ENV=/path/to/env render.sh   (after python build_meshes.py and python build_scene.py)
source "$(dirname "$0")/../activate_env.sh" "${HFAI_ROS_ENV:?set HFAI_ROS_ENV to the prefix made by install_env.py}" > /dev/null 2>&1
export GZ_PARTITION=illus
cd "$(dirname "$0")"
gz sim -s -r -v 2 --headless-rendering illus.sdf > render.log 2>&1 & GZ=$!
sleep 8
timeout 240 gz topic -e -t /world/illus/model/cam/link/l/sensor/cam/image -n 2 > /dev/null
kill $GZ; sleep 1; kill -9 $GZ 2>/dev/null
ls -la frames | tail -3
