#!/bin/bash
# Full lifecycle for one benchmark config: create pod -> wait -> drive -> terminate.
# Usage: run_config.sh <label> <hf-model> [driver-extra-flags]
# Self-cleaning: pod is terminated on every exit path.
set -u
cd "$(dirname "$0")"
source .env
LABEL="$1"; MODEL="$2"; DRIVER_FLAGS="${3:-}"
SSH_ORCH="ssh -i $HOME/.runpod/ssh/runpodctl-ssh-key -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -p 40961 root@103.196.86.91"

runpodctl pod create \
  --name "bench-$LABEL" \
  --image vllm/vllm-openai:latest \
  --gpu-id "NVIDIA RTX PRO 6000 Blackwell Workstation Edition" \
  --cloud-type SECURE \
  --container-disk-in-gb 160 \
  --ports "8000/http" \
  --env "{\"VLLM_API_KEY\":\"$VLLM_API_KEY\"}" \
  --docker-args "--model $MODEL --max-model-len 16384 --gpu-memory-utilization 0.92 --host 0.0.0.0 --port 8000" \
  -o json > "/tmp/pod-$LABEL.json" 2>&1
POD=$(python3 -c "import json;print(json.load(open('/tmp/pod-$LABEL.json'))['id'])" 2>/dev/null)
if [ -z "$POD" ]; then echo "CREATE-FAILED $(head -c 200 /tmp/pod-$LABEL.json)"; exit 1; fi
echo "POD $POD ($LABEL)"
trap 'runpodctl pod delete "$POD" >/dev/null 2>&1; echo "POD-TERMINATED $POD"' EXIT

BASE="https://${POD}-8000.proxy.runpod.net"
up=0
for i in $(seq 1 60); do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 15 -H "Authorization: Bearer $VLLM_API_KEY" "$BASE/v1/models" || true)
  [ "$code" = "200" ] && { up=1; echo "UP after ${i}x20s"; break; }
  sleep 20
done
[ "$up" = "1" ] || { echo "BOOT-TIMEOUT $LABEL"; exit 1; }

$SSH_ORCH "export VLLM_API_KEY=$VLLM_API_KEY
setsid nohup python3 /workspace/bench_driver.py --base $BASE --label $LABEL --minutes 12 --concurrency 24 $DRIVER_FLAGS > /workspace/bench-$LABEL.log 2>&1 < /dev/null &
echo DRIVER-STARTED"

for i in $(seq 1 40); do
  OUT=$($SSH_ORCH "grep -E 'RESULT|Traceback|Killed' /workspace/bench-$LABEL.log 2>/dev/null | head -1" 2>/dev/null || true)
  [ -n "$OUT" ] && { echo "$OUT"; exit 0; }
  sleep 30
done
echo "DRIVER-TIMEOUT $LABEL"
exit 1
