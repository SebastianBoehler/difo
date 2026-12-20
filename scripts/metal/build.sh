#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
exec python scripts/build_metal.py
