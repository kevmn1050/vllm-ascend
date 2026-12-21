# SPDX-License-Identifier: Apache-2.0
"""Loaded via AscendStoreConnector.backend_map. Non-layerwise, uncompressed path only."""

from vllm_ascend import envs
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.backend import (
    Backend,
)

from .client import Client
from .store import Store


class HF3FSBackend(Store, Backend):
    def __init__(self, parallel_config, lazy_init=False, *, scheduler=False):
        if lazy_init:
            raise NotImplementedError("compressed layerwise KV is outside this GLM-5.1 test")
        if envs.VLLM_ASCEND_HF3FS_PART_BYTES > envs.VLLM_ASCEND_HF3FS_SLOT_BYTES:
            raise ValueError("3FS part size exceeds the registered slot size")
        if scheduler:
            rank = -1
        else:
            from vllm.distributed.parallel_state import get_world_group

            rank = get_world_group().local_rank
        super().__init__(
            envs.VLLM_ASCEND_HF3FS_NAMESPACE,
            envs.VLLM_ASCEND_HF3FS_EVENTS,
            rank,
            Client,
            envs.VLLM_ASCEND_HF3FS_PART_BYTES,
        )

    @classmethod
    def create_scheduler_client(cls, parallel_config):
        return cls(parallel_config, scheduler=True)

    def set_device(self):
        if self.rank >= 0:
            import torch

            with self.operation("set_device"):
                torch.npu.set_device(torch.device(f"npu:{self.rank}"))
