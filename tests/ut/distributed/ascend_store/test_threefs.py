# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
import ctypes as c
import gc
import hashlib
import json
import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tests.ut.distributed.ascend_store import _mock_deps
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import threefs_backend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.threefs_backend import ThreeFSBackend

# In a CPU-only checkout the optional KVPP and speculative decoding imports
# need vLLM. Scope those stubs to these imports so they cannot mask other tests.
with (
    patch.dict(
        sys.modules,
        {
            "vllm_ascend.ascend_config": MagicMock(),
            "vllm_ascend.core.kv_cache_interface": MagicMock(),
            "vllm_ascend.core.kv_cache_placement": MagicMock(),
            "vllm_ascend.spec_decode.dspark_utils": MagicMock(),
        },
    )
    if _mock_deps._MOCK_VLLM_DEPS
    else nullcontext()
):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVCacheStoreSendingThread
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
        ChunkedTokenDatabase,
        KeyMetadata,
        ReqMeta,
    )
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker

CONFIG = dict(threefs_library="bridge.so", threefs_config="launcher", threefs_table="test", threefs_namespace="unit")
PARALLEL = SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1)


@pytest.fixture
def sdk(monkeypatch):
    lib = MagicMock()
    acl = MagicMock()
    acl.rt.memcpy.return_value = 0
    monkeypatch.setitem(sys.modules, "acl", acl)
    lib.three_buffer.side_effect = lambda session, size, out: setattr(out._obj, "value", 4096) or 0
    lib.three_open.side_effect = lambda config, table, out: setattr(out._obj, "value", 1) or 0
    lib.three_io.return_value = 0
    lib.three_check.return_value = 0
    with patch.object(threefs_backend, "_load", return_value=lib), patch.object(threefs_backend, "torch"):
        yield lib, acl.rt.memcpy


def test_worker_registration(sdk):
    lib, _ = sdk
    assert ThreeFSBackend.create_scheduler_client(PARALLEL) is None
    lib.three_open.assert_not_called()
    worker = KVPoolWorker.__new__(KVPoolWorker)
    worker.backend = "threefs"
    worker.backend_name = worker.backend
    worker.use_compress = False
    worker._init_backend(PARALLEL, CONFIG)
    assert isinstance(worker.m_store, ThreeFSBackend)
    assert lib.three_open.call_args.args[:2] == (b"launcher", b"test")
    worker.m_store.close()
    worker.use_compress = True
    with pytest.raises(ValueError, match="uncompressed"):
        worker._init_backend(PARALLEL, CONFIG)


@pytest.mark.parametrize("status", [-1, 0])
def test_open_requires_success_and_non_null_handle(sdk, status):
    lib, _ = sdk
    lib.three_open.side_effect = None
    lib.three_open.return_value = status
    with pytest.raises(RuntimeError, match="initialization failed"):
        ThreeFSBackend(PARALLEL, extra_config=CONFIG)
    lib.three_close.assert_not_called()


@pytest.mark.parametrize("explicit_close", [True, False])
def test_release_session_once(sdk, explicit_close):
    lib, _ = sdk
    store = ThreeFSBackend(PARALLEL, extra_config=CONFIG)
    if explicit_close:
        store.close()
        store.close()
        with pytest.raises(RuntimeError, match="closed"):
            store.exists(["x"])
    del store
    gc.collect()
    lib.three_close.assert_called_once()
    assert lib.three_close.call_args.args[0].value == 1


@pytest.mark.parametrize("options", [{}, {"use_layerwise": False}])
def test_whole_block(sdk, options):
    lib, copy = sdk
    store = ThreeFSBackend(PARALLEL, extra_config={**CONFIG, **options})
    store.register_buffer([128], [8])
    assert store.exists([]) == []
    lib.three_check.return_value = -1
    assert store.exists(["x"]) == [0]
    with pytest.raises(RuntimeError, match="before save"):
        store.exists_for_save(["x"])
    assert store.put(["x"], [[128]], [[8]]) == [True]
    copy.assert_called_once_with(4096, 8, 128, 8, 2)
    copy.reset_mock()
    assert store.get(["x"], [[128]], [[8]]) == [0]
    copy.assert_called_once_with(128, 8, 4096, 8, 1)
    lib.three_io.return_value = -1
    assert store.get(["x"], [[128]], [[8]]) == [-1]
    assert copy.call_count == 1
    with pytest.raises(RuntimeError, match="failed to store"):
        store.put(["x"], [[128]], [[8]])
    with pytest.raises(ValueError):
        store.register_buffer([128], [])
    with pytest.raises(ValueError):
        store.get(["x"], [[129]], [[8]])
    store.unregister_kv_caches()
    with pytest.raises(ValueError, match="outside registered"):
        store.get(["x"], [[128]], [[8]])
    store.close()


@pytest.mark.parametrize(
    "tp,pp,options,reason",
    [
        (16, 1, {"use_layerwise": True}, "use_layerwise"),
        (1, 1, {"use_layerwise": True}, "use_layerwise"),
        (16, 2, {}, "PP1"),
        (2, 1, {}, "TP4"),
        (4, 1, {"prefill_tp_size": 8}, "matching"),
        (16, 1, {"store_tp_size": 16}, "matching"),
        (16, 1, {"prefill_tp_size": 8}, "matching"),
        (16, 1, {"decode_tp_size": 8}, "matching"),
    ],
)
def test_unsupported_parallel_layout(tp, pp, options, reason):
    parallel = SimpleNamespace(tensor_parallel_size=tp, pipeline_parallel_size=pp)
    with pytest.raises(ValueError, match=reason):
        ThreeFSBackend(parallel, extra_config=dict(CONFIG, **options))


@pytest.mark.parametrize("tp", [4, 8, 16])
def test_sender_shards_replicated_mla_blocks(sdk, tp):
    lib, _ = sdk
    parallel = SimpleNamespace(tensor_parallel_size=tp, pipeline_parallel_size=1)
    block_size = 16
    db = ChunkedTokenDatabase([KeyMetadata("test", 0, 0, 0, 0)], [block_size], None)
    db.set_group_buffers({0: [128]}, {0: [8]})
    # One extra block after the last full round belongs to rank zero.
    blocks = list(range(17))
    num_tokens = len(blocks) * block_size
    hashes = [f"hash{i}".encode() for i in blocks]
    req = ReqMeta(req_id="r1", save_end_token=num_tokens, block_ids_by_group=[blocks], block_hashes=hashes)
    store = ThreeFSBackend(parallel, extra_config=CONFIG)
    store.register_buffer([128], [8 * len(blocks)])
    entries = db.process_token_key_strings_with_block_ids(num_tokens, hashes, blocks)
    keys = [store._key(key) for _, _, key, _, _ in entries]
    assert len(set(keys)) == len(blocks)
    for rank in range(tp):
        sender = KVCacheStoreSendingThread(
            store,
            db,
            block_size=block_size,
            tp_rank=rank,
            tp_size=tp,
            put_step=tp,
            kv_role="kv_both",
            group_uses_align_state=[False],
        )
        lib.three_check.return_value = -1
        with pytest.raises(RuntimeError, match="before save"):
            sender._handle_stored_request(req)
        lib.three_io.assert_not_called()
        lib.three_check.return_value = 0
        sender._handle_stored_request(req)
        assert [call.args[1] for call in lib.three_io.call_args_list] == keys[rank::tp]
        lib.three_io.reset_mock()
    store.close()


def test_sender_skips_existing_keys_and_never_publishes_failed_put(sdk):
    lib, copy = sdk

    def check(session, names, count, hits):
        assert count == 2
        hits[0] = 1
        return 0

    lib.three_check.side_effect = check
    store = ThreeFSBackend(PARALLEL, extra_config=CONFIG)
    store.register_buffer([128], [16])
    db = ChunkedTokenDatabase([KeyMetadata("test", 0, 0, 0)], [16], None)
    db.set_group_buffers({0: [128]}, {0: [8]})
    sender = KVCacheStoreSendingThread(store, db, block_size=16, tp_rank=0, enable_kv_event=True)
    req = ReqMeta(
        req_id="r1",
        save_end_token=32,
        block_ids_by_group=[[0, 1]],
        block_hashes=[b"h0", b"h1"],
        original_block_size=16,
    )
    lib.three_io.return_value = -1
    with pytest.raises(RuntimeError, match="failed to store"):
        sender._handle_stored_request(req)
    copy.assert_called_once_with(4096, 8, 136, 8, 2)
    assert sender.get_kv_events() == []
    lib.three_io.return_value = 0
    sender._handle_stored_request(req)
    assert len(sender.get_kv_events()) == 1
    store.close()


@pytest.mark.parametrize("tp", [4, 8, 16])
def test_whole_block_across_ranks(sdk, tmp_path, tp):
    lib, copy = sdk
    parallel = SimpleNamespace(tensor_parallel_size=tp, pipeline_parallel_size=1)
    config = dict(CONFIG, threefs_trace_dir=str(tmp_path))
    host = np.empty(5, dtype=np.uint8)
    device = c.create_string_buffer(b"ab--cde", 7)
    base = c.addressof(device)
    args = (["shared"], [[base, base + 4]], [[2, 3]])
    lib.three_buffer.side_effect = lambda session, size, out: setattr(out._obj, "value", host.ctypes.data) or 0
    key = hashlib.sha256(b"unit\0shared").hexdigest()
    drop_h2d = False

    def memcpy(dst, capacity, src, size, kind):
        if not (drop_h2d and kind == 1):
            c.memmove(dst, src, size)
        return 0

    def check(session, names, count, hits):
        for i in range(count):
            hits[i] = int(names[i] == key.encode())
        return 0

    copy.side_effect = memcpy
    lib.three_check.side_effect = check

    def worker(rank):
        with patch.object(threefs_backend, "get_tensor_model_parallel_rank", return_value=rank):
            store = ThreeFSBackend(parallel, extra_config=config)
        store.register_buffer([base], [7])
        return store

    writer = worker(tp - 1)
    assert writer.put(*args) == [True]
    writer.close()
    assert host.tobytes() == b"abcde"
    device.raw = b"..--..."
    reader = worker(0)
    assert reader.exists(["shared", "other"]) == [1, 0]
    assert reader.get(*args) == [0]
    assert device.raw == b"ab--cde"
    assert [call.args[1:] for call in lib.three_io.call_args_list] == [(key.encode(), 5, 1), (key.encode(), 5, 0)]

    # A successful H2D status alone must not certify stale device data.
    device.raw = b"..--..."
    drop_h2d = True
    assert reader.get(*args) == [-1]
    reader.close()
    rows = [json.loads(line) for line in (tmp_path / f"events-{os.getpid()}.jsonl").read_text().splitlines()]
    assert [row["op"] for row in rows] == ["register", "put", "register", "check", "get", "error"]
    assert [rows[i]["rank"] for i in (1, 4)] == [tp - 1, 0]
    assert rows[3]["hits"] == [key]
    for row in (rows[1], rows[4]):
        assert row["key"] == key and row["n"] == 5 and row["sizes"] == [2, 3]
        assert row["sha256"] == hashlib.sha256(b"abcde").hexdigest()
    assert rows[1]["npu_verified"] is False
    assert rows[4]["npu_verified"] is True
