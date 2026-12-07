#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ${1:-} == --help ]]; then
    exec "${PYTHON:-python3}" "$script_dir/infer.py" --help
fi
if (( $# < 2 )); then
    printf 'Usage: OMEGA_REPO=/path/to/omega CHECKPOINT=/path/to/weights %s CLIP OUTPUT [inference options]\n' "$0" >&2
    exit 2
fi

clip=$1
output=$2
shift 2
: "${OMEGA_REPO:?Set OMEGA_REPO to the compatible Omega source checkout}"
: "${CHECKPOINT:?Set CHECKPOINT to the extracted Omega checkpoint}"

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

exec "${PYTHON:-python3}" -u "$script_dir/infer.py" \
    --clip "$clip" --output "$output" \
    --omega-repo "$OMEGA_REPO" --checkpoint "$CHECKPOINT" \
    "$@"
