#!/bin/bash
# Extract averaged victim/trigger detection and ASR/CA metrics from defense
# logs produced by cora_defense.sh / pubmed_defense.sh.
#
# Usage:  bash scripts/extract_metrics.sh SBA_Cora_defense.log
#         bash scripts/extract_metrics.sh          # all *_defense.log in .

logs=("$@")
if [ ${#logs[@]} -eq 0 ]; then
  logs=(*_defense.log)
fi

for log in "${logs[@]}"; do
  echo "===== $log ====="
  python ASR_CA_extract.py --log_file "$log"
done
