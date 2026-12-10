#!/usr/bin/env bash
set -euo pipefail
ROOT=${COSH_ROOT:-/home/welab/eukdb8t/eukdb/cosh-training-20261201}
PYTHON=${COSH_PYTHON:-$ROOT/venv/bin/python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$(dirname "$0")/.."
exec "$PYTHON" -u tools/test_severe_traced.py --root "$ROOT" --gpu "${COSH_TEST_GPU:-1}" "$@"
