#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Python 3.15 and Poetry must already be installed; do not modify system Python.
python3.15 --version
poetry --version
bash install_native_deps.sh "$@"
if [[ -z "${CXX:-}" && "$(g++ -dumpversion)" -lt 14 ]]; then
    export CXX=g++-14
    echo 'Set CXX=g++-14 in your shell when running Mosaic or building the package.'
fi
poetry env use python3.15
poetry install
