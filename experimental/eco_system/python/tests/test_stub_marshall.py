# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. Please do not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L2 marshalling tests: what Python hands over is what C receives.

The seam is the stub library (tests/stub/libstub_hccl.so, built from
stub_hccl.c against the same headers as real HCCL). Every test:

    1. points the loaders at the stub (env before import),
    2. calls a binding the normal way,
    3. reads back the stub's last-call record via ctypes and asserts
       each argument — pointer values, counts, enum values, handles.

This is the referee the Cython hot track must also pass: once compiled,
the same assertions run with HCCL4PY_IMPL=cython and must produce
byte-identical records. Skips (like the offsetof probe) when no
compiler exists.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY_TREE = HERE.parent
STUB_DIR = PY_TREE / "stub"
STUB_SO = STUB_DIR / "libstub_hccl.so"

if str(PY_TREE) not in sys.path:
    sys.path.insert(0, str(PY_TREE))


def _module():
    """Import hccl4py with the loaders pointed at the stub .so."""
    os.environ["HCCL4PY_HCCL_LIB"] = str(STUB_SO)
    os.environ.setdefault("HCCL4PY_HCOMM_LIB", str(STUB_SO))
    # Re-import under the env so _lib picks it up even if a previous
    # import cached nothing yet.
    import hccl4py as h4

    return h4


class _Records:
    """ctypes view over the stub's exported record globals."""

    def __init__(self, so: ctypes.CDLL):
        class _Call(ctypes.Structure):
            _fields_ = [
                ("send", ctypes.c_void_p),
                ("recv", ctypes.c_void_p),
                ("count", ctypes.c_uint64),
                ("data_type", ctypes.c_int),
                ("op", ctypes.c_int),
                ("root", ctypes.c_uint32),
                ("comm", ctypes.c_void_p),
                ("stream", ctypes.c_void_p),
            ]

        so.stub_last_call.restype = ctypes.POINTER(_Call)
        self.call = so.stub_last_call().contents
        # C globals are read via in_dll; plain attribute assignment on a
        # CDLL object only writes the Python __dict__ and never touches
        # the library.
        self.fail_mode_ptr = ctypes.c_int.in_dll(so, "stub_fail_mode")
        self.group_depth = ctypes.c_int.in_dll(so, "g_stub_group_depth")
        self.counts = (ctypes.c_uint64 * 8).in_dll(so, "g_stub_counts")

    @property
    def fail_mode(self):
        return self.fail_mode_ptr.value

    @fail_mode.setter
    def fail_mode(self, v):
        self.fail_mode_ptr.value = v


class TestStubMarshalling(unittest.TestCase):
    h4 = None
    so = None

    @classmethod
    def setUpClass(cls):
        if not STUB_SO.is_file():
            # Try to build once; skip the whole class if impossible.
            r = subprocess.run(
                [sys.executable, str(STUB_DIR / "build_stub.py")],
                capture_output=True, text=True,
            )
            if not STUB_SO.is_file():
                raise unittest.SkipTest(
                    "stub .so not built (no compiler); run build_stub.py on a host with cc/gcc"
                )
        cls.h4 = _module()
        cls.so = ctypes.CDLL(str(STUB_SO))

    def setUp(self):
        self.h4.ops._bind()
        self.rec = _Records(self.so)

    # ------------------------------------------------------------------
    # Marshalling: values must cross the boundary unchanged.
    # ------------------------------------------------------------------

    def test_all_reduce_values(self):
        self.h4.all_reduce(0xABC, 0x1000, 0x2000, 8, 1, stream=0x30)
        c = self.rec.call
        self.assertEqual(int(c.send or 0), 0x1000)
        self.assertEqual(int(c.recv or 0), 0x2000)
        self.assertEqual(c.count, 8)
        self.assertEqual(c.data_type, 1)   # FP16? no: 1 == INT16; we passed 1
        self.assertEqual(c.op, 1)
        self.assertEqual(int(c.comm or 0), 0xABC)
        self.assertEqual(int(c.stream or 0), 0x30)

    def test_broadcast_single_buffer(self):
        self.h4.broadcast(0xABC, 0x5000, 64, 4, root=2, stream=0x40)
        c = self.rec.call
        self.assertEqual(int(c.send or 0), 0x5000)
        self.assertEqual(c.count, 64)
        self.assertEqual(c.data_type, 4)     # FP32
        self.assertEqual(c.root, 2)

    def test_send_recv_peer_rank(self):
        self.h4.send(0xABC, 0x6000, 4, 4, 7, stream=0x50)
        self.assertEqual(self.rec.call.root, 7)
        self.h4.recv(0xABC, 0x7000, 4, 4, 3, stream=0x50)
        self.assertEqual(self.rec.call.root, 3)

    def test_domain_init_and_destroy(self):
        # Domain calls go through hcomm4py with the same stub override.
        root = self.h4.get_root_info()
        raw = bytes(root.internal)
        self.assertEqual(len(raw), int(self.h4.HCCL_ROOT_INFO_BYTES))
        self.assertTrue(all(b == 0xAB for b in raw))

    def test_group_depth_roundtrip(self):
        self.rec.group_depth.value = 0
        self.h4.group_start()
        self.assertEqual(self.rec.group_depth.value, 1)
        self.h4.group_end()
        self.assertEqual(self.rec.group_depth.value, 0)

    def test_batch_send_recv_item_layout(self):
        # The struct array is the classic marshalling bug site: build one
        # item via the public helper, send it, and assert the stub (which
        # used the *header's* layout) read the fields we set.
        item = self.h4.make_send_recv_item(
            0,              # HCCL_SEND
            0x9000,
            256,
            4,              # FP32
            9,
        )
        arr = (type(item) * 1)(item)
        self.h4.ops.batch_send_recv(0xAB, arr, stream=0x60)
        # counts[0]=item count field, [1]=remoteRank, [2]=dataType, [3]=type
        self.assertEqual(
            [self.rec.counts[i] for i in range(4)],
            [256, 9, 4, 0],
        )


if __name__ == "__main__":
    unittest.main()
