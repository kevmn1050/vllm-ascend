# AscendStoreConnector 的 3FS KVCache 后端

本分支基于 152 推理容器使用的 vLLM-Ascend `50e0ce60849a7b6fe6f94e1de085b6fc06e7006d`，配合 vLLM `752a3a504485790a2e8491cacbb35c137339ad34` 和 [3FS vnext 的 KVCache SDK](https://github.com/deepseek-ai/3FS/tree/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/client/kvcache/lib)。[后端实现](../../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/hf3fs) 随 Python 包安装。只有选择 `hf3fs` 后才需要原生库。

## 在 152 原推理容器启动两节点功能测试

保留 `/vllm-workspace/vllm-ascend` 中现有的 50e0ce6 源码及 NPU 编译产物。将此分支克隆到另一个目录。在本分支仓库根目录执行以下命令。

```bash
HF3FS_161_BASE=/data bash tools/hf3fs/run-152-161.sh
```

该入口使用 [指南仓 ed7f458 的两节点编排脚本](https://gitcode.com/kevmn1050/mooncake-guide/blob/ed7f4589dcfe8ad3621b3c97fd729fad5c018b05/examples/3fs-vllm-e2e/README.md)。需要 152 有原推理环境、16 张空闲 NPU 和通往 161 的免交互 SSH。161 要有可写的本地 ext4/XFS 测试卷、3FS 编译依赖和 RoCEv2 网络。默认在 161 主机编译、安装到实验目录，回传客户端运行库。若客户端 ABI 不兼容，自动在 152 编译 SDK。测试完成后受控停止本轮集群，保留日志及数据。

| 选项 | 作用 |
| --- | --- |
| `GUIDE` | 指南仓的 Git 检出目录，默认 `/work/lmcache-bench/mooncake-guide-aisbench`。缺少固定提交时拉取对应功能分支。 |
| `HF3FS_WORKDIR` | 152 已存在的临时工作目录，默认 `/work/lmcache-bench`。每轮导出独立副本。 |
| `HF3FS_SSH` | 161 的 SSH 目标，默认 `root@80.48.9.161`。 |
| `HF3FS_161_BASE` | 161 已存在的本地测试卷，默认 `/data`。 |
| `--plan` | 准备脚本并打印计划，不连接 161。缺少 Git 对象时仍需访问代码仓。 |
| `--prepare-only` | 只校验 152 上的基线、构造私有部署副本，并逐文件比对本分支 HEAD。无需加载模型或连接 161。 |

脚本用**本分支当前已提交的 HEAD** 导出后端、注册表、环境配置和 C++ 桥，在临时目录中替换指南默认的外部后端补丁。原始指南仓、3FS 工作树和原推理安装不变。为了让两次服务器使用同一命名空间并分别记录日志，测试入口将配置交给指南编排器管理。

验收时检查 `PAIR_PASS` 以及 `pair-summary.json` 中的推理结果目录。该目录的 `imports.json` 应显示后端路径为 `vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.hf3fs.backend`。本测试先写入 17 个完整 KV 块，停止第一组 worker，再通过独立的 SDK 进程回读。新启动的 16 个 worker 重放同一请求，逐块核验 HBM 并比较生成的 token ID。

## 独立使用

若已安装本分支的 vLLM-Ascend 并有运行中的 3FS 集群，只需准备同一提交的 `kvcache_sdk` 安装前缀和客户端 launcher。用与 SDK 兼容的 C++20 编译器在 Linux 上构建桥接库。

```bash
export HF3FS_SDK_DIR=/work/3FS-1ef19c8/build/vllm-1ef19c8/sdk
bash tools/hf3fs/build.sh "$HF3FS_SDK_DIR"
export VLLM_ASCEND_HF3FS_BRIDGE_LIB="$HF3FS_SDK_DIR/lib/libhf3fs_bridge.so"
export VLLM_ASCEND_HF3FS_LAUNCHER=/work/private/client-152.toml
export VLLM_ASCEND_HF3FS_NAMESPACE=glm51-w8a8-tp16-experiment-01
export VLLM_ASCEND_HF3FS_TABLE=bench_demo
export PYTHONHASHSEED=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
```

在启动 vLLM 之前检查 `ldd "$VLLM_ASCEND_HF3FS_BRIDGE_LIB"`。若其依赖 SDK 的 `libjemalloc.so.2`，需为测试进程预加载同一版本，以便在启动时分配静态 TLS。使用原有 GLM 启动参数，并将以下 JSON 传给 `--kv-transfer-config`。

```json
{
  "kv_connector": "AscendStoreConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "backend": "hf3fs",
    "load_async": false,
    "use_layerwise": false,
    "discard_partial_chunks": true,
    "lookup_rpc_port": "glm51-hf3fs-test"
  }
}
```

全部环境项集中在 [envs.py](../../vllm_ascend/envs.py)。可选 `VLLM_ASCEND_HF3FS_EVENTS` 指向已创建的事件目录，默认关闭日志。默认分片为 2 MiB，每进程两个 8 MiB 注册槽，另含校验预留。旧指南使用的 `HF3FS_*` 为兼容别名，`VLLM_ASCEND_HF3FS_*` 优先。不同模型、权重、分块或并行布局必须使用不同的命名空间。用于回读的两次启动需要相同的命名空间和哈希种子。

## 范围与测试

- 仅针对非逐层、非压缩、同步读和单写者实验路径。每个 worker 在进程启动后惰性建立独立 SDK 会话。TP 共享的逻辑块使用同一个键。
- CANN 同步搬运 HBM 数据到主机，SDK 使用注册缓冲区完成 RDMA。分片写完才发布清单。读取时校验布局、长度和 SHA-256，写回后再从 HBM 回拷逐字节比较。该额外校验用于功能测试，不能据此评估性能。
- 清单和分片留在实验表内，失败写入可能产生孤立分片。请监控容量。没有实现并发覆盖、保留期限、跨机容错或自动回收。
- 下列 CPU 测试模拟 SDK 和 ACL，实际 RDMA、NPU 及模型行为需在两节点运行上面的功能测试。

```bash
python3 -B -m unittest discover -s tests/ut/distributed/ascend_store \
  -p 'test_hf3fs*.py' -t . -v
```
