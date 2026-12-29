# AscendStore with the 3FS KVCache SDK on A5

This port of [PR #27210](https://github.com/vllm-project/vllm-ascend/pull/27210) uses the vLLM-Ascend v0.30.0rc1 worker API and an unmodified [3FS vnext SDK](https://github.com/deepseek-ai/3FS/tree/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03).
The scheduler queries a worker over the existing lookup socket. Workers copy whole blocks between NPU memory and a registered host buffer for 3FS RDMA transfers.

Use **TP1, TP4, TP8 or TP16 with PP1**. Keep the same KV layout on both launches and leave prefill and decode context parallel sizes at 1. Models that set `compress_ratios` require a lazy initialization path that this backend does not support. Omit `store_tp_size` and disable layerwise mode. Start with a single KV cache group. For replicated MLA, AscendStore rotates writes across TP ranks and all ranks can load the same object. Sharded KV uses separate keys per shard.

## Build and install in the inference container

Use the Python 3.12 environment that already runs vLLM 0.30.0 on Ascend 950DT with CANN 9.1.0. Keep the same Bash terminal for both launches. Run the commands from the root of this checkout. The wheel and its installation go into a new private directory. Keep your original vLLM, torch, torch-npu and triton-ascend packages.

```bash
umask 077
set -o pipefail
A=$PWD
D=$(mktemp -d /workspace/threefs-a5.XXXXXXXX)
echo "$D"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
git -C "$A" submodule update --init --recursive
cd "$D"
SOC_VERSION="${SOC_VERSION:-ascend950dt_9582}" COMPILE_CUSTOM_KERNELS=1 \
  MAX_JOBS=8 CARGO_BUILD_JOBS=8 VLLM_BATCH_INVARIANT=0 GIT_CONFIG_GLOBAL="$D/build.gitconfig" \
  SETUPTOOLS_SCM_PRETEND_VERSION=0.30.0rc1+threefs \
  python3 -m pip wheel --no-deps --no-build-isolation --no-cache-dir -w "$D/wheel" "$A"
python3 -m pip install --no-deps --no-index --ignore-installed --target "$D/site" "$D"/wheel/vllm_ascend-*.whl
```

The SoC default comes from [the A5 openEuler build](../../Dockerfile.a5.openEuler). Set `SOC_VERSION` to your device's build target if it differs. The build needs the native build tools, pybind11 and setuptools-scm.

## Build the standalone bridge

Use a trusted SDK installation compatible with this container. The remote 3FS cluster, a writable test table, RDMA access and the SDK [launcher TOML](https://github.com/deepseek-ai/3FS/blob/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/deploy/demo/kvcache/kvcache_launcher.toml) must be ready. Set the launcher's cluster ID, management address and RDMA settings for your deployment. Check that the table accepts the model's full block size.

```bash
SDK=/absolute/path/to/3fs-sdk
LAUNCHER=/absolute/path/to/kvcache_launcher.toml
TABLE=bench_demo
MODEL=/absolute/path/to/model
TP=8
```

If you already have the SDK, skip the next block. Otherwise build the SDK from stock sources on a compatible build machine with the [3FS prerequisites](https://github.com/deepseek-ai/3FS/tree/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03). These commands assume the same container.

```bash
SDK="$D/sdk"
git init "$D/3FS"
git -C "$D/3FS" fetch --depth=1 https://github.com/deepseek-ai/3FS.git 1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03
git -C "$D/3FS" checkout --detach FETCH_HEAD
git -C "$D/3FS" submodule update --init --recursive
CC=clang-18 CXX=clang++-18 cmake -S "$D/3FS" -B "$D/build-3fs" -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=OFF -DCMAKE_TLS_VERIFY=ON \
  -DHF3FS_DEPENDENCY_BUILD_JOBS=8 -DHF3FS_ARROW_BUILD_JOBS=8 \
  -DHF3FS_ALLOCATOR_MODE=DEFAULT -DHF3FS_SHUFFLE_METHOD=g++10
cmake --build "$D/build-3fs" --parallel 8 --target hf3fs_kvcache_shared Hf3fsJemalloc_project
cmake --install "$D/build-3fs" --prefix "$SDK" --component kvcache_sdk
```

Build against `$SDK/include/KvCacheLib.h` and `$SDK/lib/libhf3fs_kvcache.so`. Use the SDK's matching jemalloc for the server process. Leave the optional local shared memory extension disabled.

```bash
cmake -S "$A/csrc/threefs" -B "$D/bridge" -DTHREEFS_SDK_ROOT="$SDK" -DCMAKE_BUILD_TYPE=Release
cmake --build "$D/bridge" --target threefs --parallel 8
unset HF3FS_LOCAL_SHM_FILE
export PYTHONPATH="$D/site${PYTHONPATH:+:$PYTHONPATH}"
VENDOR="$D/site/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
export ASCEND_CUSTOM_OPP_PATH="$VENDOR${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$VENDOR/op_api/lib:$SDK/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONHASHSEED=0 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_BATCH_INVARIANT=0 VLLM_LOGGING_LEVEL=INFO
test -r "$SDK/lib/libjemalloc.so.2" && test -r "$LAUNCHER"
LD_PRELOAD="$SDK/lib/libjemalloc.so.2" python3 -c 'import ctypes,sys,vllm_ascend; print(vllm_ascend.__file__); print(ctypes.CDLL(sys.argv[1]).three_open)' "$D/bridge/libthreefs.so"
```

For a table that can route writes to RS(4,2) erasure coding, pass `-DTHREEFS_EC_4_2=ON` on the bridge CMake configure line above and rebuild the bridge. This reserves `6 * ceil(bytes / 4)` bytes per whole block for both reads and writes, including batched IO. For example a 256 KiB payload uses 384 KiB of host memory. Only the 256 KiB payload is counted, hashed and copied to or from the NPU. The stock SDK chooses the storage policy using the table configuration. The default build and the independent, packed `three_transfer` slices support CR only. Do not use this option for an arbitrary EC layout.

Set `threefs_batch_size` in `kv_connector_extra_config` to an integer from 2 to 16 to enable batched IO. Rebuild the bridge first. Omitting the option or setting it to 1 keeps the serial API. Each worker reserves two banks of registered host memory. With 8 objects per batch and 6,904,320 bytes per object, RS(4,2) needs about 158 MiB per worker. A PUT copies the next batch from the NPU while the SDK writes the current batch. A GET reads the next batch while copying the current batch to the NPU. Each call waits for all its batches even when `load_async` is false. Keys, payloads and result ordering stay unchanged.

Check that the printed package path is under `$D/site`. Keep the same namespace across the restart. Use a fresh namespace for every different model revision, KV layout or independent run.

```bash
NS=$(basename "$D")
mkdir "$D/write" "$D/read"
PHASE=write
```

## Start vLLM in the foreground

Use your model's normal quantization and parallelism options. The example uses eight A5 devices and 128-token blocks. Set `TP=1` for a small single-device model or `TP=16` for a compatible model on 16 devices. Use paths without double quotes or backslashes.

For a model that fits on four A5 devices, run the following before the first launch to use NPUs 4–7. Keep both settings for the read phase. The trace records TP ranks 0–3. Use a fresh test directory and namespace when switching between TP4 and TP8.

```bash
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
TP=4
```

Start the server with the selected TP size.

```bash
KV=$(cat <<EOF
{
  "kv_connector": "AscendStoreConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "backend": "threefs", "use_layerwise": false, "load_async": false,
    "threefs_batch_size": 8,
    "discard_partial_chunks": true, "lookup_rpc_port": "$NS-$PHASE",
    "threefs_library": "$D/bridge/libthreefs.so",
    "threefs_config": "$LAUNCHER", "threefs_table": "$TABLE",
    "threefs_namespace": "$NS", "threefs_trace_dir": "$D/$PHASE"
  }
}
EOF
)
LD_PRELOAD="$SDK/lib/libjemalloc.so.2" python3 -m vllm.entrypoints.cli.main serve "$MODEL" \
  --host 127.0.0.1 --port 18080 --served-model-name demo \
  --tensor-parallel-size "$TP" --pipeline-parallel-size 1 --block-size 128 \
  --max-model-len 4096 --enable-prefix-caching --kv-transfer-config "$KV" \
  2>&1 | tee "$D/$PHASE.log"
```

## Test a write and a read after a cold restart

Open a second terminal in the same container and set `D` to the directory printed in the first terminal. Generate the request once. Use token IDs valid for the test model.

```bash
D=/workspace/threefs-a5.REPLACE_ME
python3 -c 'import json; print(json.dumps(dict(model="demo", prompt=list(range(300,2477)), max_tokens=8, temperature=0)))' > "$D/request.json"
```

Once the server is ready, send this request once per phase.

```bash
curl --noproxy '*' -fsS http://127.0.0.1:18080/health &&
curl --noproxy '*' -fsS http://127.0.0.1:18080/v1/completions \
  -H 'Content-Type: application/json' --data-binary @"$D/request.json"
```

1. Wait for writes to finish. Check `grep -h '"op": "put"' "$D"/write/events-*.jsonl | wc -l` in the second terminal. The request has 17 full blocks plus one token. For unsharded KV expect 17 distinct keys.
2. Stop only the foreground vLLM with Ctrl+C in the first terminal and wait for exit. Keep 3FS running. Set `PHASE=read` there and repeat the **entire** start block, including `KV=$(...)`.
3. Send the same request from the second terminal. Both requests must succeed. Run the following in the first terminal after stopping the second server.

```bash
grep 'kvpool hit tokens:' "$D/read.log" | tail -1
python3 -I - "$D" "$TP" <<'PY'
import json, pathlib, re, sys
root = pathlib.Path(sys.argv[1])
def events(phase):
    return [json.loads(line) for f in (root / phase).glob("events-*.jsonl") for line in f.read_text().splitlines()]
write, read = events("write"), events("read")
assert not any(e["op"] == "error" for e in write + read), "3FS operation failed"
puts = {e["key"]: (e["sha256"], e["n"]) for e in write if e["op"] == "put"}
gets = [e for e in read if e["op"] == "get"]
assert puts and gets, "missing PUT or GET"
assert {e["key"] for e in gets} == set(puts), "incomplete readback"
assert all(e["npu_verified"] and puts.get(e["key"]) == (e["sha256"], e["n"]) for e in gets)
assert {e["rank"] for e in gets} == set(range(int(sys.argv[2]))), "missing reader rank"
assert re.search(r"kvpool hit tokens: 2176, need to load: 2176\b", (root / "read.log").read_text())
print("PASS", len(puts), "distinct writes,", len(gets), "verified reads")
PY
```

This check targets the example request with a single full-attention group, 128-token blocks and a cold local cache. It requires all 2,176 cacheable tokens and compares each GET with the corresponding PUT and an additional NPU readback. For replicated MLA, reading all 17 blocks on every rank gives 68 verified reads on TP4, 136 on TP8 or 272 on TP16. Adjust the expected hit count for a different prompt or block size. Omit `threefs_trace_dir` for performance measurements to avoid hashing, device readback and trace file writes. Test entries remain in the table. Follow the cluster's test data retention policy.
