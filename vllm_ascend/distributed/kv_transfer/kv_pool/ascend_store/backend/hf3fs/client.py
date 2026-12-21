# SPDX-License-Identifier: Apache-2.0
"""Blocking batch IO through the 3FS vnext native KVCache SDK."""

from __future__ import annotations

import ctypes as ct
import os
import threading
import weakref
from pathlib import Path

from vllm_ascend import envs

_CHECK, _READ, _WRITE, _REMOVE = 1, 2, 3, 4
_NAMES = {1: "check", 2: "read", 3: "write", 4: "remove"}
_ERR_BYTES = 512
# The SDK manages process-global IB/monitor state.
_instance = threading.Lock()
_owner_pid: int | None = None


class KVError(RuntimeError):
    """The SDK returned a per-item failure, not a cache miss."""

    def __init__(self, op: str, index: int, code: int, detail: str):
        self.index = index
        self.code = code
        super().__init__(f"3FS {op}[{index}] failed, code={code}: {detail}")


class _Item(ct.Structure):
    _fields_ = [
        ("key", ct.c_char_p),
        ("key_size", ct.c_uint64),
        ("data", ct.c_void_p),
        ("size", ct.c_uint64),
        ("code", ct.c_int32),
        ("missing", ct.c_int32),
        ("error", ct.c_char * 192),
    ]


def _load(path):
    if not path:
        raise ValueError("build tools/hf3fs/bridge.cc and set VLLM_ASCEND_HF3FS_BRIDGE_LIB")
    lib = ct.CDLL(str(Path(path).resolve(strict=True)))
    lib.hf3fs_bridge_open.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_uint64, ct.c_uint32, ct.c_char_p]
    lib.hf3fs_bridge_open.restype = ct.c_void_p
    lib.hf3fs_bridge_io.argtypes = [
        ct.c_void_p,
        ct.c_uint32,
        ct.POINTER(_Item),
        ct.c_size_t,
        ct.c_uint64,
        ct.c_char_p,
    ]
    lib.hf3fs_bridge_io.restype = ct.c_int
    lib.hf3fs_bridge_close.argtypes = [ct.c_void_p]
    lib.hf3fs_bridge_close.restype = None
    return lib


def _release(lib, handle, pid, lock):
    if os.getpid() != pid:
        return  # Never touch inherited IB state in a forked child.
    with lock:
        lib.hf3fs_bridge_close(handle)
        _instance.release()


class Client:
    """Open one table after process creation. All calls and close are serialized."""

    def __init__(self, launcher=None, table=None, *, timeout_us=30_000_000, slot_bytes=None, slots=None, library=None):
        global _owner_pid
        self._pid = os.getpid()
        if _owner_pid not in (None, self._pid):
            raise RuntimeError("3FS initialized before fork; create workers before opening 3FS")
        launcher = launcher or envs.VLLM_ASCEND_HF3FS_LAUNCHER
        if not launcher:
            raise ValueError("set VLLM_ASCEND_HF3FS_LAUNCHER to the local KVCACHE launcher TOML")
        path = Path(launcher).resolve(strict=True)
        if not path.is_file():
            raise ValueError("launcher must be a TOML file")
        self.table = table if table is not None else envs.VLLM_ASCEND_HF3FS_TABLE
        if not (1 <= len(self.table.encode()) <= 16) or ":" in self.table or "\0" in self.table:
            raise ValueError("invalid 3FS table name")
        self.slots = slots if slots is not None else envs.VLLM_ASCEND_HF3FS_SLOTS
        self.slot_bytes = slot_bytes if slot_bytes is not None else envs.VLLM_ASCEND_HF3FS_SLOT_BYTES
        if not (1 <= self.slots <= 256 and 1 <= self.slot_bytes <= 64 << 20):
            raise ValueError("expected 1..256 slots and 1..67108864 bytes per slot")
        if not 0 < timeout_us <= (1 << 63) - 1:
            raise ValueError("timeout_us must be a positive signed 64-bit value")
        self.timeout_us = timeout_us
        self._lock = threading.Lock()
        if not _instance.acquire(blocking=False):
            raise RuntimeError("reuse the existing 3FS Client in this process")
        try:
            self._lib = _load(library or envs.VLLM_ASCEND_HF3FS_BRIDGE_LIB)
            error = ct.create_string_buffer(_ERR_BYTES)
            _owner_pid = self._pid
            self._handle = self._lib.hf3fs_bridge_open(
                os.fsencode(path), self.table.encode(), self.slot_bytes, self.slots, error
            )
            if not self._handle:
                raise RuntimeError(error.value.decode(errors="replace"))
            self._finalize = weakref.finalize(self, _release, self._lib, self._handle, self._pid, self._lock)
        except BaseException:
            _instance.release()
            raise

    def close(self):
        self._finalize()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def check(self, keys) -> list[int | None]:
        """Actual byte lengths, or None only for an SDK cache miss."""
        return self._run(_CHECK, keys)

    def read(self, keys, sizes) -> list[bytes | None]:
        """Read exact sizes, never expose stale tail bytes from a reused slot."""
        return self._run(_READ, keys, sizes=sizes)

    def write(self, keys, values) -> None:
        """Accept bytes or contiguous CPU buffers. A failed batch may be partially written."""
        self._run(_WRITE, keys, values=values)

    def remove(self, keys) -> None:
        """Remove exactly these keys. Absent keys are reported as failures."""
        self._run(_REMOVE, keys)

    def _run(self, op, keys, *, sizes=None, values=None):
        if self._pid != os.getpid():
            raise RuntimeError("cannot reuse a 3FS Client across fork")
        keys = list(keys)
        if any(not isinstance(k, bytes) or not k or len(k) > 1024 for k in keys):
            raise ValueError("keys must be bytes of length 1..1024")
        if op == _WRITE:
            values = [v if isinstance(v, bytes) else memoryview(v).cast("B") for v in values]
            sizes = list(map(len, values))
        elif op == _READ:
            sizes = list(sizes)
        else:
            sizes = [0] * len(keys)
        if len(sizes) != len(keys) or any(type(n) is not int or not 0 <= n <= self.slot_bytes for n in sizes):
            raise ValueError(f"expected one length per key in [0, {self.slot_bytes}]")
        step = self.slots if op in (_READ, _WRITE) else 512
        out = []
        with self._lock:
            if not self._finalize.alive:
                raise RuntimeError("3FS Client is closed")
            for start in range(0, len(keys), step):
                count = min(step, len(keys) - start)
                items = (_Item * count)()
                # Keep immutable inputs alive while ctypes releases the GIL.
                batch = [bytes(v) for v in values[start : start + count]] if op == _WRITE else []
                for j, item in enumerate(items):
                    key = keys[start + j]
                    item.key, item.key_size, item.size = key, len(key), sizes[start + j]
                    item.code = -1
                    if op == _WRITE:
                        item.data = ct.cast(ct.c_char_p(batch[j]), ct.c_void_p)
                error = ct.create_string_buffer(_ERR_BYTES)
                if self._lib.hf3fs_bridge_io(self._handle, op, items, count, self.timeout_us, error):
                    raise RuntimeError(error.value.decode(errors="replace"))
                for j, item in enumerate(items):
                    i = start + j
                    if item.missing and op in (_CHECK, _READ):
                        out.append(None)
                    elif item.code != 0:
                        raise KVError(_NAMES[op], i, item.code, item.error.decode(errors="replace"))
                    elif op == _CHECK:
                        out.append(item.size)
                    elif op == _READ:
                        if item.size != sizes[i]:
                            raise RuntimeError(f"3FS read[{i}] invalid length, got {item.size}, expected {sizes[i]}")
                        if item.size and not item.data:
                            raise RuntimeError(f"3FS read[{i}] null pointer for {item.size} bytes")
                        out.append(ct.string_at(item.data, item.size) if item.size else b"")
        return out
