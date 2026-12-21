#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from the separate fork checkout, keeping the installed 50e0ce6 package intact.
set -euo pipefail
umask 077
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
guide=${GUIDE:-/work/lmcache-bench/mooncake-guide-aisbench}
guide_rev=ed7f4589dcfe8ad3621b3c97fd729fad5c018b05
base=50e0ce60849a7b6fe6f94e1de085b6fc06e7006d
backend=vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend
entry=${backend//\//.}.hf3fs
case "${1:-}" in
    ""|--plan|--prepare-only) ;;
    *) echo 'usage: bash tools/hf3fs/run-152-161.sh [--plan|--prepare-only]' >&2; exit 2 ;;
esac
if ! git -C "$guide" cat-file -e "$guide_rev^{commit}" 2>/dev/null; then
    git -C "$guide" fetch --no-tags origin refs/heads/codex/3fs-vllm-e2e
fi
if ! git -C "$repo" cat-file -e "$base^{commit}" 2>/dev/null; then
    git -C "$repo" fetch --no-tags --depth=1 origin "$base"
fi
rev=$(git -C "$repo" rev-parse HEAD)
work=${HF3FS_WORKDIR:-/work/lmcache-bench}
kit=$(mktemp -d "$work/hf3fs-native.XXXXXXXX")
echo "KIT=$kit"
echo "vllm-ascend=$rev  guide=$guide_rev"
git -C "$guide" archive "$guide_rev:examples/3fs-vllm-e2e" | tar -x -C "$kit"

# Export only this backend and its configuration. The guide still verifies the
# deployed Ascend/vLLM source hashes before applying it to a fresh package copy.
git -C "$repo" diff --no-ext-diff --no-color --no-renames "$base" "$rev" -- \
    "$backend/__init__.py" "$backend/hf3fs" vllm_ascend/envs.py > "$kit/vllm-ascend-50e0ce6.patch"
git -C "$repo" show "$rev:tools/hf3fs/bridge.cc" > "$kit/sdk/bridge.cc"
git -C "$repo" show "$rev:tools/hf3fs/build.sh" > "$kit/sdk/build.sh"
cd "$kit"
# The pinned guide checks the import path after patching. Require the native
# registry entry and run its NPU and independent read probes against this package.
sed -i "s/hf3fs_ascend\.backend/$entry.backend/g" compute/prepare.py
grep -Fq "\"$entry.backend\"" compute/prepare.py
sed -i -e "s/from hf3fs_ascend\./from $entry./g" \
       -e "s/from sdk\.hf3fs import Client/from $entry.client import Client/" compute/probe.py
# Let each phase of the harness assign its own event directory and namespace.
unset VLLM_ASCEND_HF3FS_NAMESPACE VLLM_ASCEND_HF3FS_EVENTS VLLM_ASCEND_HF3FS_TABLE
unset VLLM_ASCEND_HF3FS_LAUNCHER VLLM_ASCEND_HF3FS_BRIDGE_LIB
unset VLLM_ASCEND_HF3FS_PART_BYTES VLLM_ASCEND_HF3FS_SLOT_BYTES VLLM_ASCEND_HF3FS_SLOTS
if [[ ${1:-} == --prepare-only ]]; then
    export ASCEND_SRC=${ASCEND_SRC:-/vllm-workspace/vllm-ascend}
    export VLLM_SRC=${VLLM_SRC:-/vllm-workspace/vllm}
    "${SERVICE_PYTHON:-python3}" -I compute/prepare.py "$kit"
    git -C "$repo" ls-tree -r --name-only "$rev" -- "$backend/__init__.py" "$backend/hf3fs" vllm_ascend/envs.py |
        while IFS= read -r f; do
            git -C "$repo" show "$rev:$f" | tr -d '\r' | cmp - <(tr -d '\r' < "overlay/$f")
        done
    echo "Verified native backend in $kit/overlay"
    exit 0
fi
exec bash run-152-161.sh "$@"
