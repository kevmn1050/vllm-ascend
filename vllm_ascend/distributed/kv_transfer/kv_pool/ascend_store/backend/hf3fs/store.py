# SPDX-License-Identifier: Apache-2.0
"""Synchronous host staging. Device addresses are never dereferenced by Python."""

import ctypes as ct
import json
import os
import threading
import time
from bisect import bisect_right
from contextlib import contextmanager
from pathlib import Path

from . import objects


class ACL:
    H2D, D2H = 1, 2

    def __init__(self):
        self.copy = ct.CDLL("libascendcl.so").aclrtMemcpy
        self.copy.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int]
        self.copy.restype = ct.c_int

    def transfer(self, spans, host, direction):
        base = ct.addressof((ct.c_ubyte * len(host)).from_buffer(host))
        offset = 0
        for device, n in spans:
            cpu = base + offset
            dst, src = (cpu, device) if direction == self.D2H else (device, cpu)
            rc = self.copy(dst, n, src, n, direction)
            if rc:
                raise OSError(f"aclrtMemcpy kind={direction} size={n} offset={offset} rc={rc}")
            offset += n


class Store:
    def __init__(self, namespace, directory, rank, factory, part_bytes=2 << 20):
        self.namespace = namespace
        self.rank = rank
        self.pid = os.getpid()
        self.path = Path(directory) / f"events-{self.pid}.jsonl" if directory else None
        self.part_bytes = part_bytes
        self._factory, self._client, self._acl = factory, None, None
        self._lock = threading.RLock()
        self.starts, self.ends = [], []
        if not namespace:
            raise ValueError("VLLM_ASCEND_HF3FS_NAMESPACE must uniquely identify this model and KV layout")
        if self.path and not self.path.parent.is_dir():
            raise ValueError("VLLM_ASCEND_HF3FS_EVENTS must reference an existing directory")
        if not 4096 <= part_bytes <= 8 << 20:
            raise ValueError("VLLM_ASCEND_HF3FS_PART_BYTES must be in [4096, 8388608]")

    def _event(self, op, **fields):
        if self.path is None:
            return
        row = dict(op=op, ns=self.namespace, rank=self.rank, pid=self.pid, ns_time=time.time_ns(), **fields)
        with self.path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, separators=(",", ":")) + "\n")

    @contextmanager
    def operation(self, name):
        with self._lock:
            try:
                if os.getpid() != self.pid:
                    raise RuntimeError("using 3FS client after fork is unsupported")
                yield
            except Exception as exc:
                self._event("error", action=name, detail=repr(exc))
                raise

    @property
    def client(self):
        if self._client is None:
            self._client = self._factory()
        return self._client

    def register_buffer(self, ptrs, lengths):
        with self.operation("register"):
            regions = sorted(zip(ptrs, lengths, strict=True))
            if not regions:
                raise ValueError("no NPU regions")
            starts, ends = [], []
            for start, n in regions:
                if type(start) is not int or type(n) is not int or start <= 0 or n <= 0 or start + n > 1 << 64:
                    raise ValueError("invalid NPU registration")
                if ends and start <= ends[-1]:
                    ends[-1] = max(ends[-1], start + n)
                else:
                    starts.append(start)
                    ends.append(start + n)
            self.starts, self.ends = starts, ends
            self._acl = ACL()
            self._event("register", regions=len(starts))

    def _key(self, key):
        return objects.manifest_key(self.namespace, key)

    def exists(self, keys):
        with self.operation("check"):
            ids = [self._key(k) for k in keys]
            if not ids:
                return []
            hits = objects.check(self.client, ids)
            self._event("check", count=len(ids), hits=[k.hex() for k, hit in zip(ids, hits, strict=True) if hit])
            return hits

    def _requests(self, keys, addrs, sizes):
        items = []
        for key, pointers, lengths in zip(keys, addrs, sizes, strict=True):
            spans = list(zip(pointers, lengths, strict=True))
            if not spans or sum(lengths) > objects.MAX_BYTES:
                raise ValueError("empty or oversized KV block")
            for p, n in spans:
                i = bisect_right(self.starts, p) - 1
                if type(n) is not int or type(p) is not int or n <= 0 or i < 0 or p + n > self.ends[i]:
                    raise ValueError("KV span outside registered NPU memory")
            items.append((self._key(key), spans, list(lengths)))
        return items

    def _snapshot(self, spans, sizes):
        data = bytearray(sum(sizes))
        self._acl.transfer(spans, data, ACL.D2H)
        return data

    def put(self, keys, addrs, sizes):
        with self.operation("put"):
            for key, spans, layout in self._requests(keys, addrs, sizes):
                data = self._snapshot(spans, layout)
                checksum = objects.publish(self.client, key, layout, data, self.part_bytes)
                self._event("put", key=key.hex(), sizes=layout, sha256=checksum, n=len(data))
            return [0] * len(keys)

    def get(self, keys, addrs, sizes):
        with self.operation("get"):
            for key, spans, layout in self._requests(keys, addrs, sizes):
                data, checksum = objects.fetch(self.client, key, layout)
                self._acl.transfer(spans, data, ACL.H2D)
                # Intentional for a functional test. This extra D2H is costly.
                if self._snapshot(spans, layout) != data:
                    raise OSError(f"NPU readback mismatch {key.hex()}")
                self._event("get", key=key.hex(), sha256=checksum, n=len(data), npu_verified=True)
            return [0] * len(keys)
