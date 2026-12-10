#!/usr/bin/env bash
# Build a project image and run the environment check inside it.
#
# Usage: scripts/envcheck.sh [base|gpu|synthcity] [env_check.py args...]
#   base       CPU image (docker/Dockerfile.base), what CI's unit stage uses
#   gpu        CUDA 13 image (docker/Dockerfile.gpu), e.g. on a GB10 / DGX Spark
#   synthcity  CUDA 13 + synthcity image (docker/Dockerfile.synthcity)
#
# On hosts with an NVIDIA GPU, gpu/synthcity runs get --gpus all and
# --expect-cuda automatically. Results are written to envcheck-results/.
#
# Verbosity is passed through to env_check.py: -v shows probe timings and full
# tracebacks; -vv / --debug also traces this script and shows the full
# (--progress=plain) docker build output.
set -euo pipefail

FLAVOR="${1:-base}"
[ $# -gt 0 ] && shift
case "$FLAVOR" in
  base|gpu|synthcity) ;;
  *) echo "usage: $0 [base|gpu|synthcity] [env_check.py args...]" >&2; exit 2 ;;
esac

cd "$(dirname "$0")/.."
BUILD_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --debug|-vv|-vvv) BUILD_ARGS+=(--progress=plain); set -x ;;
  esac
done

IMAGE="stg-${FLAVOR}:local"
CHECK_IMAGE="stg-envcheck:${FLAVOR}"

# ${arr[@]+...} keeps empty arrays safe under set -u on bash 3.2 (macOS).
docker build ${BUILD_ARGS[@]+"${BUILD_ARGS[@]}"} -f "docker/Dockerfile.${FLAVOR}" -t "$IMAGE" .
docker build ${BUILD_ARGS[@]+"${BUILD_ARGS[@]}"} -f docker/Dockerfile.envcheck \
  --build-arg BASE_IMAGE="$IMAGE" -t "$CHECK_IMAGE" .

RUN_ARGS=(--rm -v "$PWD/envcheck-results:/out")
CHECK_ARGS=(--json "/out/${FLAVOR}-$(uname -m).json")
if [ "$FLAVOR" != base ] && command -v nvidia-smi >/dev/null 2>&1; then
  RUN_ARGS+=(--gpus all)
  CHECK_ARGS+=(--expect-cuda)
fi

mkdir -p envcheck-results
docker run "${RUN_ARGS[@]}" "$CHECK_IMAGE" "${CHECK_ARGS[@]}" "$@"
