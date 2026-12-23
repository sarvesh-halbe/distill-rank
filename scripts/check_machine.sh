#!/usr/bin/env bash
# Report what the lab machine has. Changes nothing.
echo "== system";  uname -srm; grep PRETTY_NAME /etc/os-release 2>/dev/null
echo "== gpu";     nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu --format=csv
echo "== gpu jobs"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
echo "== memory";  free -h
echo "== disk";    df -h "$HOME"
echo "== tools"
for t in python3 conda uv git tmux java; do printf '%-8s %s\n' "$t" "$(command -v $t || echo missing)"; done
python3 --version
