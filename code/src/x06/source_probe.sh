#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p .x06_tools
repo=.x06_tools/BeliefPPG
if [ ! -d "$repo/.git" ]; then
 git clone --no-checkout https://github.com/eth-siplab/BeliefPPG.git "$repo"
fi
if [ ! -f .x06_tools/commit.txt ]; then
 git -C "$repo" rev-parse HEAD > .x06_tools/commit.txt
fi
commit=$(cat .x06_tools/commit.txt)
git -C "$repo" checkout --detach "$commit"
git -C "$repo" diff --exit-code
printf 'PINNED_COMMIT=%s\n' "$commit"
git -C "$repo" ls-tree -r --name-only "$commit"
# Source only; never execute download or training scripts.
git -C "$repo" archive --format=zip --output="$(pwd)/.x06_tools/BeliefPPG_source.zip" "$commit"
echo SOURCE_PROBE_COMPLETE_TRAINING_NOT_STARTED
