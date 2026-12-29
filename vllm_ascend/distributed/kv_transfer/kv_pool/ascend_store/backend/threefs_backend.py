# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Experimental 3FS vnext backend using the optional csrc/threefs bridge."""

import ctypes as c
import hashlib
import json
import os
import threading
import weakref
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import torch
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.logger import logger

from .base import Backend


def _load(path):
    lib = c.CDLL(path)
    ptr = c.c_void_p
    lib.three_open.argtypes = [c.c_char_p, c.c_char_p, c.POINTER(ptr)]
    lib.three_close.argtypes = [ptr]
    lib.three_close.restype = None
    lib.three_buffer.argtypes = [ptr, c.c_size_t, c.POINTER(ptr)]
    lib.three_io.argtypes = [ptr, c.c_char_p, c.c_size_t, c.c_int]
    lib.three_check.argtypes = [ptr, c.POINTER(c.c_char_p), c.c_size_t, c.POINTER(c.c_int)]
    return lib


def _bind_batch(lib):
    ptr = c.c_void_p
    size = c.c_size_t
    try:
        lib.three_batch_buffer.argtypes = [ptr, size, size, c.POINTER(ptr), c.POINTER(size)]
        lib.three_batch_io.argtypes = [
            ptr,
            c.POINTER(c.c_char_p),
            c.POINTER(size),
            size,
            size,
            c.c_int,
            c.POINTER(c.c_int),
        ]
    except AttributeError as exc:
        raise RuntimeError("threefs_batch_size > 1 requires rebuilding the 3FS bridge with batch support") from exc


class _Block(NamedTuple):
    name: bytes
    segments: list[tuple[int, int]]
    size: int

    def copy(self, host: int, put: bool) -> int:
        import acl

        # Keep ACL calls on the caller's device thread. Never copy EC padding.
        for device, n in self.segments:
            rc = acl.rt.memcpy(host, n, device, n, 2) if put else acl.rt.memcpy(device, n, host, n, 1)
            if rc:
                return rc
            host += n
        return 0


class _TransferTrace:
    """Opt-in whole-block diagnostics. Only a traced GET reads back device memory."""

    def __init__(self, directory: str, namespace: str):
        if not isinstance(directory, str) or not Path(directory).is_absolute() or not Path(directory).is_dir():
            raise ValueError("threefs_trace_dir must be an existing absolute directory")
        self._path = Path(directory) / f"events-{os.getpid()}.jsonl"
        self._worker = dict(pid=os.getpid(), rank=get_tensor_model_parallel_rank(), ns=namespace)

    def record(self, op: str, **fields) -> None:
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(self._path, flags, 0o600), "a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(self._worker, op=op, **fields)) + "\n")

    def transfer(self, name: bytes, segments: list[tuple[int, int]], put: bool, digest: str) -> int:
        sizes = [size for _, size in segments]
        if not put and not self._verify_readback(segments, digest):
            self.record("error", key=name.decode(), detail="3FS device readback failed")
            logger.error("3FS device readback failed for key=%s", name[:12].decode())
            return -1
        self.record(
            "put" if put else "get", key=name.decode(), n=sum(sizes), sizes=sizes, sha256=digest, npu_verified=not put
        )
        return 0

    @staticmethod
    def _verify_readback(segments: list[tuple[int, int]], expected: str) -> bool:
        import acl

        digest = hashlib.sha256()
        scratch = c.create_string_buffer(max(size for _, size in segments))
        for device, size in segments:
            if acl.rt.memcpy(c.addressof(scratch), size, device, size, 2):
                return False
            digest.update(memoryview(scratch)[:size])
        return digest.hexdigest() == expected


class ThreeFSBackend(Backend):
    """Whole-block KV storage for the AscendStore pointer/length API."""

    @classmethod
    def create_scheduler_client(cls, parallel_config):
        # Whole-block lookups use the existing worker RPC. Only workers open the SDK.
        return None

    def __init__(self, parallel_config, lazy_init=False, *, extra_config):
        if extra_config.get("use_layerwise", False) is not False:
            raise ValueError("ThreeFS on this AscendStore version requires use_layerwise=False")
        if lazy_init:
            raise ValueError("ThreeFS requires uncompressed KV buffers")
        if parallel_config.pipeline_parallel_size != 1:
            raise ValueError("The experimental 3FS backend requires PP1")
        # AscendStore assigns whole-block keys and write ownership.
        tp = parallel_config.tensor_parallel_size
        if tp not in (1, 4, 8, 16):
            raise ValueError("3FS supports TP1, TP4, TP8 or TP16 in whole-block mode")
        if "store_tp_size" in extra_config or any(
            extra_config.get(field, tp) != tp for field in ("prefill_tp_size", "decode_tp_size")
        ):
            raise ValueError("ThreeFS requires matching KV layouts")
        self._batch_size = extra_config.get("threefs_batch_size", 1)
        if type(self._batch_size) is not int or not 1 <= self._batch_size <= 16:
            raise ValueError("threefs_batch_size must be an integer from 1 to 16")
        self._lock = threading.RLock()
        self._config = extra_config["threefs_config"].encode()
        self._table = extra_config["threefs_table"].encode()
        self._namespace = extra_config["threefs_namespace"].encode()
        if not self._namespace:
            raise ValueError("Use a nonempty namespace unique to the model revision and KV layout")
        self._trace = extra_config.get("threefs_trace", False)
        directory = extra_config.get("threefs_trace_dir")
        self._events = _TransferTrace(directory, extra_config["threefs_namespace"]) if directory is not None else None
        self.device_id = torch.npu.current_device()
        self._lib = _load(extra_config["threefs_library"])
        if self._batch_size > 1:
            _bind_batch(self._lib)
            logger.info("3FS batched IO enabled, threefs_batch_size=%d", self._batch_size)
        self._session = c.c_void_p()
        self._ranges = []
        self._closed = False
        self.ensure_initialized()

    def ensure_initialized(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("3FS backend is closed")
            if not self._session.value:
                if self._lib.three_open(self._config, self._table, c.byref(self._session)) or not self._session.value:
                    raise RuntimeError("3FS table initialization failed")
                # Whole-block workers can release their backend without calling close().
                self._release = weakref.finalize(self, self._lib.three_close, self._session)
                # Don't run SDK shutdown concurrently with daemon threads during interpreter exit.
                self._release.atexit = False

    def set_device(self):
        torch.npu.set_device(self.device_id)

    def register_buffer(self, ptrs, lengths):
        ranges = []
        for address, length in zip(ptrs, lengths, strict=True):
            if address <= 0 or length <= 0:
                raise ValueError("Invalid NPU buffer address or length")
            ranges.append((address, address + length))
        # Prefix maxima keep overlapping registrations searchable without
        # implicitly joining adjacent regions into one larger allocation.
        ranges.sort()
        end = 0
        for i, (start, stop) in enumerate(ranges):
            end = max(end, stop)
            ranges[i] = (start, end)
        with self._lock:
            self._ranges = ranges
            if self._events:
                self._events.record("register")

    def unregister_kv_caches(self):
        with self._lock:
            self._ranges.clear()

    def remove_all(self):
        raise RuntimeError("Cannot clear a shared 3FS table. Restart with a fresh threefs_namespace.")

    def _key(self, key):
        return hashlib.sha256(self._namespace + b"\0" + key.encode()).hexdigest().encode()

    def exists(self, keys):
        return self._exists(keys, for_save=False)

    def exists_for_save(self, keys):
        # A failed check cannot tell the writer which objects are safe to publish.
        return self._exists(keys, for_save=True)

    def _exists(self, keys, *, for_save):
        n = len(keys)
        if not n:
            return []
        names = (c.c_char_p * n)(*(self._key(k) for k in keys))
        hits = (c.c_int * n)()
        with self._lock:
            self.ensure_initialized()
            if self._lib.three_check(self._session, names, n, hits):
                if self._events:
                    self._events.record("error", detail="3FS check failed")
                if for_save:
                    raise RuntimeError("3FS check failed before save")
                logger.warning("3FS check failed, treating batch as misses")
                return [0] * n
            if self._events:
                self._events.record("check", hits=[name.decode() for name, hit in zip(names, hits) if hit])
        if self._trace:
            logger.info("THREEFS_CHECK %d/%d", sum(hits), n)
        return list(hits)

    def _block(self, key, addresses, lengths):
        segments = list(zip(addresses, lengths, strict=True))
        if not segments:
            raise ValueError("KV segment outside registered NPU ranges")
        size = 0
        for address, n in segments:
            i = bisect_right(self._ranges, (address, float("inf"))) - 1
            if n <= 0 or i < 0 or address + n > self._ranges[i][1]:
                raise ValueError("KV segment outside registered NPU ranges")
            size += n
        return _Block(self._key(key), segments, size)

    def _finish(self, block, host, put, rc):
        name, segments, size = block
        if rc:
            logger.error("3FS transfer failed, rc=%d", rc)
            if self._events:
                self._events.record("error", key=name.decode(), detail=f"3FS transfer failed, rc={rc}")
        elif self._trace or self._events:
            digest = hashlib.sha256((c.c_ubyte * size).from_address(host)).hexdigest()
            if self._events:
                rc = self._events.transfer(name, segments, put, digest)
            if self._trace:
                logger.info(
                    "THREEFS_%s key=%s bytes=%d rc=%d digest=%s",
                    "PUT" if put else "GET",
                    name[:12].decode(),
                    size,
                    rc,
                    digest,
                )
        return rc

    def _single(self, block, put):
        host = c.c_void_p()
        rc = self._lib.three_buffer(self._session, block.size, c.byref(host))
        if not rc and not put:
            rc = self._lib.three_io(self._session, block.name, block.size, 0)
        if not rc:
            rc = block.copy(host.value, put)
        if not rc and put:
            rc = self._lib.three_io(self._session, block.name, block.size, 1)
        return self._finish(block, host.value, put, rc)

    def _batch_io(self, blocks, start, put):
        count = len(blocks)
        names = (c.c_char_p * count)(*(block.name for block in blocks))
        sizes = (c.c_size_t * count)(*(block.size for block in blocks))
        statuses = (c.c_int * count)()
        if self._lib.three_batch_io(self._session, names, sizes, start, count, int(put), statuses):
            return [-1] * count
        return list(statuses)

    def _pipeline(self, blocks, put):
        width = self._batch_size
        host, stride = c.c_void_p(), c.c_size_t()
        size = max(block.size for block in blocks)
        rc = self._lib.three_batch_buffer(self._session, size, 2 * width, c.byref(host), c.byref(stride))
        if rc or not host.value or stride.value < size:
            return [self._finish(block, None, put, -1) for block in blocks]

        def slots(batch, start):
            for i, block in enumerate(batch):
                yield block, host.value + (start + i) * stride.value

        results = []

        def finish(batch, start, statuses):
            for (block, ptr), status in zip(slots(batch, start), statuses, strict=True):
                if not put and not status:
                    status = block.copy(ptr, False)
                results.append(self._finish(block, ptr, put, status))

        def prepare(batch, start):
            if put and any(block.copy(ptr, True) for block, ptr in slots(batch, start)):
                # Never submit stale data after an incomplete device copy.
                finish(batch, start, [-1] * len(batch))
                raise RuntimeError("3FS failed to store a batch after a device copy failure")

        previous, previous_start = blocks[:width], 0
        prepare(previous, previous_start)
        if len(blocks) <= width:
            finish(previous, previous_start, self._batch_io(previous, previous_start, put))
            return results

        # Only one SDK call owns the session at a time. The other bank can
        # be copied concurrently. Join even on ACL/trace exceptions before
        # releasing the session lock, so close/resize can never race the SDK.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="threefs-io") as io:
            pending = io.submit(self._batch_io, previous, previous_start, put)
            for offset in range(width, len(blocks), width):
                batch = blocks[offset : offset + width]
                start = offset % (2 * width)
                prepare(batch, start)
                statuses = pending.result()
                pending = io.submit(self._batch_io, batch, start, put)
                finish(previous, previous_start, statuses)
                previous, previous_start = batch, start
            finish(previous, previous_start, pending.result())
        return results

    def _transfer(self, keys, addrs, sizes, put):
        self.set_device()
        with self._lock:
            self.ensure_initialized()
            blocks = [self._block(*args) for args in zip(keys, addrs, sizes, strict=True)]
            # Submitting duplicate writes together risks an SDK write conflict.
            if not blocks or self._batch_size == 1 or (put and len({b.name for b in blocks}) != len(blocks)):
                return [self._single(block, put) for block in blocks]
            return self._pipeline(blocks, put)

    def put(self, keys, addrs, sizes):
        results = self._transfer(keys, addrs, sizes, True)
        # This sender ignores return values and publishes KV events after put().
        if any(results):
            raise RuntimeError("3FS failed to store one or more KV blocks")
        return [True] * len(results)

    def get(self, keys, addrs, sizes):
        return self._transfer(keys, addrs, sizes, False)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._session.value:
                self._release()
                self._session = c.c_void_p()
