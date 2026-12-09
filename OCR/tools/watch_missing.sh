#!/bin/bash
# Liveness-aware watcher for the Colab OCR run. Exits (=> notifies the agent) when:
#   the OCR process is gone, the log shows Killed/Traceback/SUMMARY, or done-count >= $1 (optional target).
# Prints a status line every check so the output file doubles as a progress log.
cd "$(dirname "$0")/../.." || exit 1
TARGET=${1:-0}
FAILS=0
while true; do
  out=$(cat <<'EOF' | timeout 90 .tools/colab exec -s fk-t4 --timeout 40 2>&1
import subprocess, re
log = open("/content/missing.log").read()
log = log[log.rfind("manifest "):]  # only the current run (log is appended across restarts)
alive = subprocess.run("pgrep -f 'ocr_stream.py --manifest manifest_missing'", shell=True, capture_output=True).returncode == 0
prog = re.findall(r"(\d+)/(\d+) frames\s+([\d.]+) fps", log[-3000:])
mem = subprocess.run("free -m | awk 'NR==2{print $3\"/\"$2\" MB\"}'", shell=True, capture_output=True, text=True).stdout.strip()
bad = "Killed" in log[-3000:] or "Traceback" in log[-3000:]
done = "SUMMARY" in log[-3000:]
print(f"STATUS alive={alive} bad={bad} done={done} prog={prog[-1] if prog else None} mem={mem}")
EOF
)
  line=$(echo "$out" | grep STATUS)
  echo "$(date -u +%H:%M:%SZ) ${line:-EXEC_FAILED: $(echo "$out" | tail -1 | cut -c1-120)}"
  if [[ -z "$line" ]]; then
    FAILS=$((FAILS + 1))
    [[ $FAILS -ge 3 ]] && { echo "UNREACHABLE x$FAILS"; exit 0; }
  else
    FAILS=0
    [[ "$line" == *"alive=False"* || "$line" == *"bad=True"* || "$line" == *"done=True"* ]] && exit 0
    n=$(echo "$line" | sed -nE "s/.*prog=\('([0-9]+)'.*/\1/p")
    [[ "$TARGET" -gt 0 && -n "$n" && "$n" -ge "$TARGET" ]] && { echo "TARGET_REACHED $n"; exit 0; }
  fi
  sleep 300
done
