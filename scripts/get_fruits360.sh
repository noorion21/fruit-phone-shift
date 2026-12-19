#!/usr/bin/env bash
# Downloads only the Fruits-360 folders listed in a config (sparse checkout), pinned to one commit.
# Source: Mihai Oltean, Fruits-360, https://github.com/fruits-360/fruits-360-100x100 (CC BY-SA 4.0). Not re-hosted here.
# Usage: bash scripts/get_fruits360.sh configs/final.json
set -e
CONFIG=${1:-configs/final.json}
COMMIT=4a3e02797b3c954df5e694d521017fb6d0191152
mkdir -p data/external
if [ ! -d data/external/fruits-360/.git ]; then
  git clone --filter=blob:none --no-checkout https://github.com/fruits-360/fruits-360-100x100.git data/external/fruits-360
fi
FOLDERS=$(python3 -c "import json,sys; c=json.load(open('$CONFIG')); print('\n'.join(f'{s}/{f}' for v in c['classes'].values() for f in v for s in ('Training','Test')))")
cd data/external/fruits-360
git sparse-checkout init --no-cone
printf '%s/\n' "$FOLDERS" | sed 's/^/\//' > .git/info/sparse-checkout
git checkout -q $COMMIT
git log -1 --format="Fruits-360 commit %H (%cd)"
