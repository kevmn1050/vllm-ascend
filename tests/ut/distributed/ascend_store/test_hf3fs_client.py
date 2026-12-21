# SPDX-License-Identifier: Apache-2.0

"""Offline contract tests for Python ownership and per-item error handling."""

import ctypes as ct
import unittest
from unittest.mock import Mock, patch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.hf3fs import client as hf3fs


class TestHF3FSClient(unittest.TestCase):
    def setUp(self):
        self.lib = Mock()
        self.lib.hf3fs_bridge_open.return_value = 123
        load = patch.object(hf3fs, "_load", return_value=self.lib)
        load.start()
        self.addCleanup(load.stop)
        self.client = hf3fs.Client(__file__, "unit", slots=2, slot_bytes=64, library=__file__)
        self.addCleanup(self.client.close)

    def test_batches_reuse_buffers_and_preserve_binary_keys(self):
        data, buffers = {}, [ct.create_string_buffer(64) for _ in range(2)]

        def io(handle, op, items, count, timeout, error):
            self.assertEqual(handle, 123)
            for i, item in enumerate(items):
                ptr = ct.c_void_p.from_address(ct.addressof(item) + hf3fs._Item.key.offset)
                key = ct.string_at(ptr.value, item.key_size)
                item.code = 0
                if op == hf3fs._WRITE:
                    data[key] = ct.string_at(item.data, item.size)
                elif key in data:
                    item.size = len(data[key])
                    if op == hf3fs._READ:
                        buffers[i].raw = data[key]
                        item.data = ct.addressof(buffers[i])
                else:
                    item.code, item.missing = 7007, 1
            return 0

        self.lib.hf3fs_bridge_io.side_effect = io
        keys = [b"\0A", b"\0B", b"C", b"D", b"E"]
        values = [b"", b"\xff\0", bytearray(b"abc"), memoryview(bytes(64)), b"end"]
        self.client.write(keys, values)
        self.assertEqual(self.lib.hf3fs_bridge_io.call_count, 3)
        self.assertEqual(data, dict(zip(keys, values, strict=True)))
        sizes = list(map(len, values))
        self.assertEqual(self.client.check(keys + [b"?"]), sizes + [None])
        self.assertEqual(self.client.read(keys + [b"?"], sizes + [0]), values + [None])
        with self.assertRaisesRegex(RuntimeError, "invalid length"):
            self.client.read([keys[0]], [1])

    def test_failure_is_not_a_miss_or_success(self):
        def io(handle, op, items, count, timeout, error):
            for item in items:
                item.code = 0
            if count == 1:
                items[0].code = 7007 if op == hf3fs._READ else 7030
            return 0

        self.lib.hf3fs_bridge_io.side_effect = io
        keys = [b"one", b"two", b"three"]
        with self.assertRaises(hf3fs.KVError) as error:
            self.client.read(keys, [0] * 3)
        self.assertEqual((error.exception.index, error.exception.code), (2, 7007))
        with self.assertRaises(hf3fs.KVError) as error:
            self.client.write(keys, [b"X"] * 3)
        self.assertEqual((error.exception.index, error.exception.code), (2, 7030))

    def test_missing_marker_only_applies_to_reads_and_checks(self):
        def missing(handle, op, items, count, timeout, error):
            items[0].code, items[0].missing = 7007, 1
            return 0

        self.lib.hf3fs_bridge_io.side_effect = missing
        self.assertEqual(self.client.check([b"absent"]), [None])
        self.assertEqual(self.client.read([b"absent"], [1]), [None])
        with self.assertRaises(hf3fs.KVError):
            self.client.remove([b"absent"])

    def test_null_read_pointer_and_batch_failure(self):
        def null_data(handle, op, items, count, timeout, error):
            items[0].code = 0
            items[0].data = None
            return 0

        self.lib.hf3fs_bridge_io.side_effect = null_data
        with self.assertRaisesRegex(RuntimeError, "null pointer"):
            self.client.read([b"key"], [8])

        def failed(handle, op, items, count, timeout, error):
            error.value = b"bridge timeout"
            return -1

        self.lib.hf3fs_bridge_io.side_effect = failed
        with self.assertRaisesRegex(RuntimeError, "bridge timeout"):
            self.client.check([b"key"])

    def test_open_failure_releases_process_slot(self):
        self.client.close()
        self.lib.hf3fs_bridge_open.side_effect = [None, 456]
        with self.assertRaises(RuntimeError):
            hf3fs.Client(__file__, "unit", slots=2, slot_bytes=64, library=__file__)
        with hf3fs.Client(__file__, "unit", slots=2, slot_bytes=64, library=__file__) as reopened:
            self.assertEqual(reopened.check([]), [])
        self.lib.hf3fs_bridge_close.assert_called_with(456)

    def test_bad_arguments_never_submit(self):
        with self.assertRaises(ValueError):
            self.client.write([b"key"], [bytes(65)])
        with self.assertRaises(ValueError):
            self.client.read([b"key"], [])
        with self.assertRaises(ValueError):
            self.client.check([b""])
        self.lib.hf3fs_bridge_io.assert_not_called()

    def test_ownership(self):
        with self.assertRaisesRegex(RuntimeError, "reuse"):
            hf3fs.Client(__file__, "unit", slots=2, slot_bytes=64, library=__file__)
        with patch.object(hf3fs.os, "getpid", return_value=-1), self.assertRaisesRegex(RuntimeError, "fork"):
            self.client.check([b"key"])
        self.client.close()
        self.client.close()
        self.lib.hf3fs_bridge_close.assert_called_once_with(123)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.client.check([])
