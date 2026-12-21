# AscendStoreConnector 的 3FS KVCache 后端

[HF3FSBackend](../../vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/hf3fs) 通过 [C++ 桥接源码](bridge.cc) 调用 [3FS vnext KVCache SDK](https://github.com/deepseek-ai/3FS/tree/1ef19c8e60e3f6f5efdaa95c640c5ca7969bfc03/src/client/kvcache/lib)。只有选择 `hf3fs` 后端时才需要桥接库和 SDK。桥与 SDK 需要兼容的 C++20 编译器和运行时 ABI。

构建、安装、部署和测试脚本统一维护在 [GitCode 的 mooncake-guide](https://gitcode.com/kevmn1050/mooncake-guide/tree/codex/3fs-vllm-e2e/examples/3fs-vllm-e2e)。指南使用本分支同一提交的 Python 包和桥接源码。

## 接口配置

在 `--kv-transfer-config` 中选择同步、非逐层模式。

```json
{
  "kv_connector": "AscendStoreConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "backend": "hf3fs",
    "load_async": false,
    "use_layerwise": false,
    "discard_partial_chunks": true
  }
}
```

[envs.py](../../vllm_ascend/envs.py) 定义了环境变量。启动前需要提供以下配置。

| 变量 | 用途 |
| --- | --- |
| `VLLM_ASCEND_HF3FS_BRIDGE_LIB` | 本地 `libhf3fs_bridge.so` 的路径 |
| `VLLM_ASCEND_HF3FS_LAUNCHER` | 3FS KVCache 客户端的 launcher TOML 路径 |
| `VLLM_ASCEND_HF3FS_NAMESPACE` | 区分模型、权重、分块和并行布局的非空标识，所有 TP rank 共享 |

## 适用范围

每个 worker 在进程启动后按需建立独立的 SDK 会话。当前实现支持同步读、单写者和非压缩模式。默认分片为 2 MiB，每个进程有两个 8 MiB 注册槽。所有分片写完后才发布清单。读取时校验长度、布局和 SHA-256，写回 HBM 后再回拷核对。这些拷贝和校验会增加时延。中断的写入可能留下孤立分片，后端不自动回收。
