#!/bin/bash
# Run every simulation experiment of the paper in sequence (about 7 h on two cores).
cd "$(dirname "$0")/.."
python experiments/theory.py
for E in main idlim eta uplink downlink nuav scaling perturb maritime ais py30 learning; do
  python experiments/run.py $E --procs ${NPROC:-2}
done
