# Optional 3FS bridge

Build against the vnext KVCache SDK. Use the SDK's matching runtime libraries.

```sh
cmake -S csrc/threefs -B build/threefs -DTHREEFS_SDK_ROOT="$SDK_PREFIX"
cmake --build build/threefs --target threefs
```

Set `threefs_library` in `kv_connector_extra_config` to the absolute path of
`libthreefs.so`. The stock SDK uses registered RDMA buffers. No additional
build flag is required for the experimental Linux ELF extension proposed in
[3FS RFC 498](https://github.com/deepseek-ai/3FS/issues/498).

## Whole-block transfers

Select `AscendStoreConnector` and `kv_role="kv_both"`. Set `backend="threefs"`, `use_layerwise=false`, `threefs_library`, `threefs_config` (the SDK launcher file), `threefs_table` and `threefs_namespace` in `kv_connector_extra_config`. Use a distinct namespace for each model revision and KV layout. Reuse that namespace when restarting with the same layout to read existing entries.

Whole-block mode accepts TP1 or TP16 with PP1 and matching KV layouts. Omit `store_tp_size`. AscendStore assigns write ownership and constructs the keys. With replicated MLA KV, TP16 and no context parallelism, block number `i` is written by rank `i % 16`. Each rank can read the same object. This port of [PR #27210](https://github.com/vllm-project/vllm-ascend/pull/27210) targets the AscendStore API at `50e0ce6`. It accepts only uncompressed, whole-block KV transfers. The scheduler sends lookups to a worker. Each worker receives the connector settings and registers NPU address and length pairs directly.

For optional diagnostics, set `threefs_trace_dir` to an existing absolute path in a private directory. Each worker appends JSON lines to `events-<pid>.jsonl`. Events identify the process, TP rank, namespace and operation. Checks list the hashed keys found. Successful transfers include the hashed object key, segment lengths, total byte count and SHA-256 of the host buffer. On GET the worker also copies the data back from the NPU and rejects the block if the digest differs. The trace contains no raw KV bytes. Leave this option unset for performance runs to avoid extra device transfers, hashing and file writes.

## Local SHM

Only use this in an isolated single-host deployment with one trusted client,
one IB device, a private tmpfs mount and the same effective UID. Address and
rkey matching does not authenticate callers. Never enable it on shared or
externally accessible clusters. IB is still required.

1. Build the matching 3FS storage service and extended SDK. Start both
   storage and the worker with the same fresh absolute path, for example
   `export HF3FS_LOCAL_SHM_FILE="$(mktemp -d /dev/shm/hf3fs.XXXXXXXX)/buffer"`.
   Run the command once and propagate the resulting value to both processes.
2. Allow at least 256 MiB plus 64 KiB of tmpfs space and enough memlock.
   The first allocation reserves at least 256 MiB for a full 16-slot wave,
   even with a smaller configured depth. Larger first requests require more
   space. The mapping cannot grow after publication.
3. Check the SDK's LOCAL_SHM GET and PUT counters on clean shutdown. Verify
   the payload against a control run with the variable unset. Use a fresh
   directory after stopping both processes on failure.

With the variable unset the bridge always uses standard registration. With
the variable set and the optional SDK symbol absent it warns and falls back
to standard registration. A failed allocation on a capable SDK raises an
error. Storage may still use RDMA for individual nonmatching descriptors.
This option covers CPU-side payload movement only. H2D still uses ACL memcpy.
