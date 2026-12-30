#!/bin/bash
# SITL campaign worker (single pass; run ONE worker: parallel missions raise the simulated-time latency): 3 methods x 5 seeds, RTF 6
cd "$(dirname "$0")"; mkdir -p logs/claims
JOBS="HFAI:0 IG-SM:0 MS:0 HFAI:1 IG-SM:1 MS:1 HFAI:2 IG-SM:2 MS:2 HFAI:3 IG-SM:3 MS:3 HFAI:4 IG-SM:4 MS:4"
for J in $JOBS; do
  M=${J%%:*}; S=${J##*:}
  [ -f logs/${M}_s${S}/done ] && continue
  mkdir logs/claims/${M}_${S} 2>/dev/null || continue
  ./run_sitl.sh $M $S 30 6 3 >> logs/batch.log 2>&1
  if [ -f logs/${M}_s${S}/ship.pkl ]; then
    touch logs/${M}_s${S}/done
    mkdir -p ../results/sitl/${M}_s${S}; cp logs/${M}_s${S}/*.pkl ../results/sitl/${M}_s${S}/   # raw results kept in the repository
  fi
done
echo "WORKER $1 FINISHED" >> logs/batch.log
