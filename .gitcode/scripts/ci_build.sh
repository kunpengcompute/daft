#!/bin/bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/ci_env.sh"

echo ">>> [1/3] check-toolchain"
make check-toolchain

echo ">>> [2/3] prepare .venv"
if [ ! -e .venv ]; then
    make .venv
fi
echo ".venv -> $(readlink -f .venv)"

echo ">>> [3/3] make build"
make build

ls -lh daft/daft.abi3.so
.venv/bin/python -c "import daft; print('daft import ok:', daft.__file__)"
