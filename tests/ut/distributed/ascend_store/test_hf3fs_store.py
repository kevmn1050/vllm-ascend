# SPDX-License-Identifier: Apache-2.0

"""Host-memory stand-in for ACL and a byte dictionary stand-in for the remote SDK."""

import ctypes as ct
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.hf3fs import objects
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.hf3fs.store import Store


class FakeClient:
    def __init__(self):
        self.data = {}
        self.writes = []
        self.fail_at = 0

    def write(self, keys, values):
        for key, value in zip(keys, values, strict=True):
            if len(self.writes) + 1 == self.fail_at:
                raise RuntimeError("injected failure")
            self.writes.append(key)
            self.data[key] = bytes(value)

    def check(self, keys):
        return [len(self.data[k]) if k in self.data else None for k in keys]

    def read(self, keys, sizes):
        return [self.data.get(k) for k in keys]


class TestHF3FSStore(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.client = FakeClient()
        self.buffers = [ct.create_string_buffer(os.urandom(6500), 6500) for _ in range(4)]
        self.ptrs = [ct.addressof(b) for b in self.buffers]
        self.sizes = [[1200, 6100]]
        self.keys = ["logical-key"]
        self.corrupt = False
        self.rc = 0

        def copy(dst, cap, src, n, kind):
            self.assertEqual(cap, n)
            if self.rc:
                return self.rc
            ct.memmove(dst, src, n)
            if self.corrupt and kind == 1:
                ct.c_ubyte.from_address(dst).value ^= 1
            return 0

        fixture = patch.object(ct, "CDLL")
        fixture.start().return_value.aclrtMemcpy.side_effect = copy
        self.addCleanup(fixture.stop)
        self.backend = self.new("test", 0)

    def new(self, namespace, rank):
        s = Store(namespace, self.folder, rank, lambda: self.client, part_bytes=4096)
        s.register_buffer(self.ptrs, [6500] * 4)
        return s

    def put(self):
        return self.backend.put(self.keys, [self.ptrs[:2]], self.sizes)

    def get(self, backend=None):
        return (backend or self.backend).get(self.keys, [self.ptrs[2:]], self.sizes)

    def test_two_spans_part_crosses_boundary_rank_reuse(self):
        self.assertEqual(self.backend.exists(self.keys), [0])
        self.assertEqual(self.put(), [0])
        self.assertEqual(len(self.client.writes), 3)
        self.assertEqual(self.client.writes[-1], objects.manifest_key("test", self.keys[0]))
        other = self.new("test", 15)
        self.assertEqual(other.exists(self.keys + ["other"]), [1, 0])
        self.assertEqual(self.get(other), [0])
        self.assertEqual(self.new("another", 0).exists(self.keys), [0])
        for a, b, n in zip(self.buffers[:2], self.buffers[2:], self.sizes[0], strict=True):
            self.assertEqual(a.raw[:n], b.raw[:n])
        events = [json.loads(r) for r in other.path.read_text().splitlines()]
        self.assertTrue(any(r.get("npu_verified") and r["rank"] == 15 for r in events))

    def test_interrupted_publish_is_not_visible(self):
        for number in (2, 3):
            self.client.fail_at = len(self.client.writes) + number
            with self.assertRaisesRegex(RuntimeError, "injected"):
                self.put()
            self.assertEqual(self.backend.exists(self.keys), [0])
        self.client.fail_at = 0
        self.put()
        self.assertEqual(self.get(), [0])

    def test_missing_corrupt_and_wrong_layout_rejected_before_copy(self):
        self.put()
        old = self.buffers[2].raw
        with self.assertRaisesRegex(OSError, "layout"):
            self.backend.get(self.keys, [self.ptrs[2:]], [[1199, 6101]])
        key = self.client.writes[0]
        self.client.data[key] = bytes(4096)
        with self.assertRaisesRegex(OSError, "checksum"):
            self.get()
        del self.client.data[key]
        with self.assertRaisesRegex(OSError, "missing"):
            self.get()
        self.assertEqual(old, self.buffers[2].raw)
        self.client.data[self.client.writes[-1]] = b"short"
        with self.assertRaisesRegex(OSError, "manifest"):
            self.backend.exists(self.keys)

    def test_no_dereference_on_bad_region_or_geometry(self):
        with patch.object(self.backend._acl, "transfer") as transfer:
            for addresses, lengths in [
                ([0], [16]),
                ([self.ptrs[0] + 6400], [101]),
                ([self.ptrs[0]], [0]),
                ([], []),
                ([self.ptrs[0]], [1, 2]),
            ]:
                with self.assertRaises(ValueError):
                    self.backend.put(self.keys, [addresses], [lengths])
            transfer.assert_not_called()
        self.assertFalse(self.client.writes)

    def test_registration_merges_overlaps_and_rejects_invalid_regions(self):
        start = self.ptrs[0]
        self.backend.register_buffer([start + 512, start, start + 1024], [512, 640, 256])
        self.assertEqual(self.backend.starts, [start])
        self.assertEqual(self.backend.ends, [start + 1280])
        for ptrs, lengths in [([], []), ([0], [8]), ([start], [0]), ([start], []), ([(1 << 64) - 1], [2])]:
            with self.assertRaises(ValueError):
                self.backend.register_buffer(ptrs, lengths)

    def test_acl_error_and_hbm_corruption_are_fatal(self):
        self.rc = 19
        with self.assertRaisesRegex(OSError, "rc=19"):
            self.put()
        self.rc = 0
        self.put()
        self.corrupt = True
        with self.assertRaisesRegex(OSError, "NPU readback"):
            self.get()
        self.assertEqual(sum(json.loads(r)["op"] == "error" for r in self.backend.path.read_text().splitlines()), 2)

    def test_sdk_failure_is_not_a_cache_miss(self):
        with (
            patch.object(self.client, "check", side_effect=OSError("timeout")),
            self.assertRaisesRegex(OSError, "timeout"),
        ):
            self.backend.exists(self.keys)
        self.backend.pid -= 1
        with self.assertRaisesRegex(RuntimeError, "fork"):
            self.backend.exists(self.keys)
