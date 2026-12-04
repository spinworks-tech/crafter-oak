#!/usr/bin/env bash
# Fetch the human + agent gameplay logs (Lidayan et al., PNAS 2026; MIT licence).
# About 2.4 GB, ~12k numpy files. Lands in data/humans_in_crafter_data/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
if [ -d data/humans_in_crafter_data/.git ]; then
  echo "already present: data/humans_in_crafter_data"; exit 0
fi
git clone --depth 1 https://github.com/alyd/humans_in_crafter_data data/humans_in_crafter_data
echo "done. summarise with: .venv/bin/python -m crafteroak.stats data/humans_in_crafter_data"
