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
#   4. No flag: main.py trains Identity on a small table and writes a run folder.
#   5. STG_MODE: the service trains CTGAN, keeps the model and samples from it, with no network.
#   6. S3: on a MinIO server, the storage tests pass, and main.py trains Identity
#      with s3:// URIs for the config, the input and the output.
set -euo pipefail

image=$1; shift
root=$(cd "$(dirname "$0")/.." && pwd)
layout=(-v "$root/src:/app/src" -v "$root/tests:/app/tests" -v "$root/config:/app/config"
        -v "$root/setup.cfg:/app/setup.cfg" -v "$root/pyproject.toml:/app/pyproject.toml"
        -v "$root/main.py:/app/main.py")
work=$(mktemp -d)
net=stg-check-$$
minio=stg-minio-$$
cleanup() {
  docker rm -f "$minio" >/dev/null 2>&1 || true
  docker network rm "$net" >/dev/null 2>&1 || true
  docker run --rm -v "$work:/w" "$image" rm -rf /w/out >/dev/null 2>&1 || true
  rm -rf "$work"
}
trap cleanup EXIT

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
docker run --rm "${layout[@]}" -v "$work:/w" -e STG_RUN_ID=check \
  -e SYNTHESIZER_CONFIG_PATH=/w/config.json -e TRANSFORMED_DATA_PATH=/w/in \
  -e SYNTHESIZER_OUTPUT_PATH=/w/out "$image" | tail -2
samples=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['synthetic_data'])" "$work/out/Identity/check/manifest.json")
rows=$(( $(wc -l < "$work/out/Identity/check/$samples") - 1 ))
echo "$samples rows: $rows"
[ "$rows" -eq 20 ] || { echo "FAIL: expected 20 rows"; exit 1; }
[ -f "$work/out/Identity/check/manifest.json" ] || { echo "FAIL: no manifest.json"; exit 1; }
python3 - "$work/out/Identity/check" <<'PY'
import json, sys
run = sys.argv[1]
outputs = json.load(open(f"{run}/manifest.json"))["outputs"]
system = [json.loads(line) for line in open(f"{run}/metrics/system.jsonl")]
print("metrics/system.jsonl rows:", len(system), "| events:", system[0]["event"], "->", system[-1]["event"])
assert {"metrics/train.jsonl", "metrics/system.jsonl"} <= set(outputs), "FAIL: the manifest does not list the metrics"
assert system[0]["event"] == "start" and system[-1]["event"] == "stop", "FAIL: no start and stop samples"
PY

echo "== STG_MODE: the service keeps a CTGAN model and samples from it, with no network"
echo '{"epochs": 1, "batch_size": 50}' > "$work/in/config.json"
# Mount this checkout's run_mode.py: main's published image can have an older one.
service=(docker run --rm --network none "${layout[@]}" -v "$work:/w" -v "$root/docker/run_mode.py:/tmp/run_mode.py")
"${service[@]}" -e STG_MODE=train -e STG_MODEL=CTGAN -e STG_INPUT_DIR=/w/in -e STG_MODEL_DIR=/w/out/model "$image" python /tmp/run_mode.py | tail -2
"${service[@]}" -e STG_MODE=sample -e STG_SAMPLES=20 -e STG_MODEL_DIR=/w/out/model -e STG_OUTPUT_DIR=/w/out/samples "$image" python /tmp/run_mode.py | tail -2
samples=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['synthetic_data'])" "$work/out/samples/run.json")
rows=$(( $(wc -l < "$work/out/samples/$samples") - 1 ))
[ "$rows" -eq 20 ] || { echo "FAIL: expected 20 rows from the kept model"; exit 1; }
"${service[@]}" -e STG_MODE=probe "$image" python /tmp/run_mode.py | grep '"outbound_network": "blocked"' || { echo "FAIL: the probe must report a blocked network"; exit 1; }
rm "$work/in/config.json"

echo "== S3: start MinIO"
# pgsty/minio is a community build of MinIO (the official images are no longer published).
MINIO_IMAGE=pgsty/minio:RELEASE.2026-08-04T00-00-00Z@sha256:b6bfe7239bfc83fb90d31612d9704d86039dd714f7904b3f1ad68f211e602372
docker network create "$net" >/dev/null
docker run -d --name "$minio" --network "$net" \
  -e MINIO_ROOT_USER=stgcheck -e MINIO_ROOT_PASSWORD=stgcheck-secret \
  "$MINIO_IMAGE" server /data >/dev/null
s3=(--network "$net" -e AWS_ENDPOINT_URL="http://$minio:9000" -e AWS_ACCESS_KEY_ID=stgcheck
    -e AWS_SECRET_ACCESS_KEY=stgcheck-secret -e AWS_DEFAULT_REGION=us-east-1)
for _ in $(seq 30); do
  docker run --rm "${s3[@]}" "$image" python -c "from stg import storage; storage.s3_client().list_buckets()" \
    >/dev/null 2>&1 && break
  sleep 1
done

echo "== S3: storage tests"
docker run --rm "${layout[@]}" "${s3[@]}" -e STG_TEST_S3_ENDPOINT="http://$minio:9000" "$image" \
  pytest tests/unit/test_storage.py -q -p no:cacheprovider | tail -1

echo "== S3: main.py trains Identity with s3:// URIs"
docker run --rm "${layout[@]}" "${s3[@]}" -v "$work:/w:ro" "$image" python -c "
from stg import storage
storage.s3_client().create_bucket(Bucket='stg-check')
for name in ('transform_output.csv', 'checkpoint.json', 'data_info.json'):
    storage.write_bytes('s3://stg-check/in/' + name, open('/w/in/' + name, 'rb').read())
storage.write_bytes('s3://stg-check/config.json', open('/w/config.json', 'rb').read())
"
docker run --rm "${layout[@]}" "${s3[@]}" -e STG_RUN_ID=check -e STG_REQUIRE_OBJECT_STORAGE=1 \
  -e SYNTHESIZER_CONFIG_PATH=s3://stg-check/config.json -e TRANSFORMED_DATA_PATH=s3://stg-check/in \
  -e SYNTHESIZER_OUTPUT_PATH=s3://stg-check/runs "$image" | tail -1
docker run --rm "${layout[@]}" "${s3[@]}" "$image" python -c "
import json
from stg import storage
run = 's3://stg-check/runs/Identity/check/'
manifest = json.loads(storage.read_text(run + 'manifest.json'))
rows = len(storage.read_csv(run + manifest['synthetic_data']))
print('s3', manifest['synthetic_data'], 'rows:', rows, '| manifest storage:', manifest['storage'])
assert rows == 20 and manifest['storage'] == 's3', 'FAIL: S3 run is not complete'
system = storage.read_text(run + 'metrics/system.jsonl').splitlines()
print('s3 metrics/system.jsonl rows:', len(system))
assert len(system) >= 2 and 'metrics/train.jsonl' in manifest['outputs'], 'FAIL: S3 run has no metrics'
"
echo "All mode checks passed for $image"
