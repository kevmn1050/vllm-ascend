# SPDX-License-Identifier: Apache-2.0

"""AscendStore registration and lazy initialization without a native SDK or NPU."""

import importlib
import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import backend_map
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.backend import Backend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.hf3fs import backend, client


class TestHF3FSBackend(unittest.TestCase):
    def setUp(self):
        config = {
            "VLLM_ASCEND_HF3FS_NAMESPACE": "glm-test",
            "VLLM_ASCEND_HF3FS_PART_BYTES": "4096",
            "VLLM_ASCEND_HF3FS_SLOT_BYTES": "8192",
            "VLLM_ASCEND_HF3FS_SLOTS": "3",
            "VLLM_ASCEND_HF3FS_LAUNCHER": __file__,
            "VLLM_ASCEND_HF3FS_BRIDGE_LIB": __file__,
            "VLLM_ASCEND_HF3FS_TABLE": "test_table",
            "VLLM_ASCEND_HF3FS_EVENTS": "",
        }
        environ = patch.dict(os.environ, config)
        environ.start()
        self.addCleanup(environ.stop)

    def test_registered_class_matches_backend_contract(self):
        # _mock_deps replaces the backend package. Check the real registry too.
        registry = Path(backend.__file__).parents[1] / "__init__.py"
        spec = runpy.run_path(str(registry))["backend_map"]["hf3fs"]
        self.assertEqual(backend_map["hf3fs"], spec)
        cls = getattr(importlib.import_module(spec["path"]), spec["name"])
        self.assertIs(cls, backend.HF3FSBackend)
        self.assertTrue(issubclass(cls, Backend))
        self.assertFalse(cls.__abstractmethods__)

    def test_scheduler_avoids_worker_device_and_sdk_initialization(self):
        torch = Mock()
        with (
            patch.dict(sys.modules, {"torch": torch}),
            patch("vllm.distributed.parallel_state.get_world_group") as group,
            patch.object(client, "_load") as load,
        ):
            scheduler = backend.HF3FSBackend.create_scheduler_client(None)
            scheduler.set_device()
            self.assertEqual(scheduler.exists([]), [])
            group.assert_not_called()
            torch.npu.set_device.assert_not_called()
            load.assert_not_called()

    def test_guide_namespace_alias_and_explicit_override(self):
        with patch.dict(os.environ, {"HF3FS_NAMESPACE": "guide-run"}):
            self.assertEqual(backend.HF3FSBackend.create_scheduler_client(None).namespace, "glm-test")
            del os.environ["VLLM_ASCEND_HF3FS_NAMESPACE"]
            self.assertEqual(backend.HF3FSBackend.create_scheduler_client(None).namespace, "guide-run")

    def test_worker_uses_local_rank_and_opens_sdk_on_first_lookup(self):
        def miss(handle, op, items, count, timeout, error):
            self.assertEqual(op, client._CHECK)
            items[0].code, items[0].missing = 7007, 1
            return 0

        torch = Mock()
        with (
            patch.dict(sys.modules, {"torch": torch}),
            patch("vllm.distributed.parallel_state.get_world_group", return_value=SimpleNamespace(local_rank=7)),
            patch.object(client, "_load") as load,
        ):
            library = load.return_value
            library.hf3fs_bridge_open.return_value = 123
            library.hf3fs_bridge_io.side_effect = miss
            worker = backend.HF3FSBackend(None)
            self.assertEqual((worker.rank, worker.namespace, worker.part_bytes), (7, "glm-test", 4096))
            self.assertIsNone(worker.path)
            worker.set_device()
            torch.device.assert_called_once_with("npu:7")
            torch.npu.set_device.assert_called_once_with(torch.device.return_value)
            load.assert_not_called()
            self.assertEqual(worker.exists(["prefix"]), [0])
            self.addCleanup(worker.client.close)
            self.assertEqual(worker.batch_is_exist(["prefix"]), [0])
            load.assert_called_once_with(__file__)
            library.hf3fs_bridge_open.assert_called_once()
            args = library.hf3fs_bridge_open.call_args.args
            self.assertEqual(args[:4], (os.fsencode(Path(__file__).resolve()), b"test_table", 8192, 3))

    def test_reject_unsupported_mode_and_invalid_configuration_before_open(self):
        with self.assertRaises(NotImplementedError):
            backend.HF3FSBackend(None, lazy_init=True)
        for field, value in [("PART_BYTES", "8193"), ("PART_BYTES", "32"), ("NAMESPACE", "")]:
            with (
                self.subTest(field=field, value=value),
                patch.dict(os.environ, {"VLLM_ASCEND_HF3FS_" + field: value}),
                self.assertRaises(ValueError),
            ):
                backend.HF3FSBackend.create_scheduler_client(None)
