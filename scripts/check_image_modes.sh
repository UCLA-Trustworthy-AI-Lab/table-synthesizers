#!/bin/bash
# Check the run modes of an image (docker/run_mode.py) without the repo checkout.
#
#   scripts/check_image_modes.sh <image> <STAGE>...
#
# Mount only the paths that the Dockerfiles copy, so the checks use this
# checkout's code and tests, also when <image> is main's published image.
# Checks:
#   1. TEST_<STAGE>_ON=1 collects its tests (pytest --collect-only).
#   2. Two flags stop the run with exit code 2.
#   3. No flag and no config: main.py stops with the config error.
#   4. No flag: main.py trains Identity on a small table and writes synthetic_data.csv.
set -euo pipefail

image=$1; shift
root=$(cd "$(dirname "$0")/.." && pwd)
layout=(-v "$root/src:/app/src" -v "$root/tests:/app/tests" -v "$root/config:/app/config"
        -v "$root/setup.cfg:/app/setup.cfg" -v "$root/pyproject.toml:/app/pyproject.toml"
        -v "$root/main.py:/app/main.py" -v "$root/data_splits:/app/data_splits")
work=$(mktemp -d)
trap 'docker run --rm -v "$work:/w" "$image" rm -rf /w/out >/dev/null 2>&1 || true; rm -rf "$work"' EXIT

for stage in "$@"; do
  echo "== TEST_${stage}_ON=1 collects its tests"
  docker run --rm "${layout[@]}" -e "TEST_${stage}_ON=1" -e PYTEST_ADDOPTS="--collect-only -q" "$image" \
    | tail -1
done

echo "== Two flags stop the run"
set +e
out=$(docker run --rm "${layout[@]}" -e TEST_UNIT_ON=1 -e TEST_EDGE_ON=1 "$image" 2>&1); code=$?
set -e
echo "$out"
[ "$code" -eq 2 ] && grep -q "only one" <<<"$out" || { echo "FAIL: expected exit 2 and 'only one', got exit $code"; exit 1; }

echo "== No flag and no config: main.py stops with the config error"
set +e
out=$(docker run --rm "${layout[@]}" "$image" 2>&1); code=$?
set -e
echo "$out" | tail -2
[ "$code" -ne 0 ] && grep -q "Config path must be provided" <<<"$out" || { echo "FAIL: expected the config error, got exit $code"; exit 1; }

echo "== No flag: main.py trains Identity"
mkdir -p "$work/in" "$work/out"
cp "$root/tests/integration/test_data/dataloader/checkpoint.json" \
   "$root/tests/integration/test_data/dataloader/data_info.json" "$work/in/"
echo '{"model": "Identity", "N": 20}' > "$work/config.json"
python3 - "$work/in" <<'PY'
import csv, json, os, random, sys
d = sys.argv[1]
ckpt = json.load(open(os.path.join(d, "checkpoint.json")))
cols = [c + s for c, p in ckpt["transformers_parameters"].items() for s in p["transformed_surfixes"]]
rng = random.Random(0)
with open(os.path.join(d, "transform_output.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(cols)
    w.writerows([[round(rng.random(), 4) for _ in cols] for _ in range(50)])
PY
docker run --rm "${layout[@]}" -v "$work:/w" \
  -e SYNTHESIZER_CONFIG_PATH=/w/config.json -e TRANSFORMED_DATA_PATH=/w/in \
  -e SYNTHESIZER_OUTPUT_PATH=/w/out "$image" | tail -3
rows=$(( $(wc -l < "$work/out/synthetic_data.csv") - 1 ))
echo "synthetic_data.csv rows: $rows"
[ "$rows" -eq 20 ] || { echo "FAIL: expected 20 rows"; exit 1; }
echo "All mode checks passed for $image"
