#!/usr/bin/env bash
set -euo pipefail

repo="/home/sa/opposing-magnet-e06/Opposing-Magnet Pair System"
python_bin="/home/sa/Opposing-Magnet Pair System/venv/bin/python"
config="experiments/E06_magnet_time_2x2/config.yaml"
experiment_root="experiments/E06_magnet_time_2x2"
run_root="$experiment_root/run_001"

cd "$repo"
export CUDA_VISIBLE_DEVICES=0
export PYTHONNOUSERSITE=1
export PYTHONPATH=/home/sa/e06_deps
export MPLBACKEND=Agg

status_file="$run_root/locked_test_status.txt"
trap 'exit_code=$?; printf "exit_code=%s\nfinished_at=%s\n" "$exit_code" "$(date --iso-8601=seconds)" > "$status_file"' EXIT

echo "E06 locked test started at $(date --iso-8601=seconds)"
echo "host=$(hostname)"
echo "git_head=$(git rev-parse HEAD)"
echo "git_branch=$(git branch --show-current)"

"$python_bin" - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path("experiments/E06_magnet_time_2x2")
config = root / "config.yaml"
pre_run = root / "pre_run_audit.json"
lock = root / "run_001/checkpoint_lock.json"
authorization = root / "locked_test_authorization.json"

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

auth = json.loads(authorization.read_text(encoding="utf-8"))
checks = {
    "authorized": auth.get("authorized") is True,
    "experiment": auth.get("experiment_id") == "E06",
    "config": auth.get("config_sha256") == sha256(config),
    "pre_run": auth.get("pre_run_audit_sha256") == sha256(pre_run),
    "checkpoint_lock": auth.get("checkpoint_lock_sha256") == sha256(lock),
    "checkpoint_count": json.loads(lock.read_text(encoding="utf-8")).get("count") == 12,
    "test_absent_before_start": not (root / "run_001/test").exists(),
}
print("LOCKED_TEST_WRAPPER_CHECKS=" + json.dumps(checks, ensure_ascii=False, sort_keys=True))
if not all(checks.values()):
    raise SystemExit("locked-test wrapper gate failed")
PY

sha256sum -c "$run_root/checkpoint_hashes.sha256" >/dev/null
sha256sum -c "$run_root/history_hashes.sha256" >/dev/null
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader

"$python_bin" e06_evaluate.py --config "$config" --locked-test

find "$run_root/test" -type f -print0 | sort -z | xargs -0 sha256sum > "$run_root/test_artifact_hashes.sha256"
sha256sum "$run_root/metrics.json" "$run_root/contrast_metrics.json" "$run_root/failures.csv" > "$run_root/result_hashes.sha256"
echo "E06 locked test completed at $(date --iso-8601=seconds)"
