# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Experimental 3FS vnext backend using the optional csrc/threefs bridge."""

import ctypes as c
import hashlib
import json
import os
import threading
import weakref
from pathlib import Path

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

    def _transfer(self, keys, addrs, sizes, put):
        import acl

        results = []
        self.set_device()
        with self._lock:
            self.ensure_initialized()
            for key, addresses, lengths in zip(keys, addrs, sizes, strict=True):
                segments = list(zip(addresses, lengths, strict=True))
                if not segments or any(
                    n <= 0 or not any(lo <= a and a + n <= hi for lo, hi in self._ranges) for a, n in segments
                ):
                    raise ValueError("KV segment outside registered NPU ranges")
                size = sum(n for _, n in segments)
                host = c.c_void_p()
                rc = self._lib.three_buffer(self._session, size, c.byref(host))
                name = self._key(key)
                if not rc and not put:
                    rc = self._lib.three_io(self._session, name, size, 0)
                if not rc:
                    offset = 0
                    for device, n in segments:
                        p = host.value + offset
                        # ACL_MEMCPY_DEVICE_TO_HOST = 2, ACL_MEMCPY_HOST_TO_DEVICE = 1.
                        rc = acl.rt.memcpy(p, n, device, n, 2) if put else acl.rt.memcpy(device, n, p, n, 1)
                        if rc:
                            break
                        offset += n
                if not rc and put:
                    rc = self._lib.three_io(self._session, name, size, 1)
                if rc:
                    logger.error("3FS transfer failed, rc=%d", rc)
                    if self._events:
                        self._events.record("error", key=name.decode(), detail=f"3FS transfer failed, rc={rc}")
                elif self._trace or self._events:
                    digest = hashlib.sha256((c.c_ubyte * size).from_address(host.value)).hexdigest()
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
                results.append(rc)
        return results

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
