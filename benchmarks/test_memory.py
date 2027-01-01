"""Small synthetic checks. These are independent of the historical workloads."""
import ctypes as ct
import os
from pathlib import Path
import unittest

import numpy as np

from memory.provenance import ProvenanceGraph
from memory.lookup import active_id


class ProvenanceTest(unittest.TestCase):
    def test_cascade(self):
        graph = ProvenanceGraph()
        for name in ("source", "summary", "claim", "neighbor"):
            graph.add_node(name, name)
        for child, parent in (("summary", "source"), ("claim", "summary"), ("summary", "claim")):
            graph.add_edge(child, parent, "DERIVED_FROM")
        self.assertEqual(graph.revoke("source"), {"source", "summary", "claim"})
        self.assertEqual(graph.status("claim"), "REVOKED")
        self.assertIsNone(active_id(graph, "claim"))
        self.assertEqual(active_id(graph, "neighbor"), "neighbor")
        self.assertIsNone(active_id(graph, "missing"))
        self.assertEqual(graph.status("neighbor"), "ACTIVE")

    def test_ambiguous_name(self):
        graph = ProvenanceGraph()
        graph.add_node("first", "Team")
        graph.add_node("second", "team")
        self.assertIsNone(active_id(graph, "TEAM"))


class PhaseTest(unittest.TestCase):
    def test_write_and_match(self):
        suffix = "dll" if os.name == "nt" else "so"
        library = Path("build", f"W2-kernel-025.{suffix}").resolve()
        write = ct.CDLL(str(library)).write_direct
        write.argtypes = [ct.c_void_p] * 7 + [ct.c_int, ct.c_double, ct.c_void_p]
        write.restype = None
        state = np.zeros((2, 1024, 256), dtype=np.float32)
        slots = np.array([4, 7], dtype=np.int64)
        keys = np.array([1., 0., 0., 0., 0., 0.])
        phases = np.ones(64)
        phases[32:] = 0
        values = np.ones(32)
        gates = np.ones(1)
        high = np.zeros(1, dtype=np.uint8)
        selected = np.zeros(1, dtype=np.uint8)
        args = [x.ctypes.data for x in (state, slots, keys, phases, values, gates, high)]
        write(*args, 1, .9, selected.ctypes.data)
        self.assertEqual(selected[0], 0)
        self.assertFalse(state.any())
        high[0] = 1
        write(*args, 1, .9, selected.ctypes.data)
        self.assertEqual(selected[0], 1)
        np.testing.assert_array_equal(state[0, 4, :32], values)
        np.testing.assert_array_equal(state[0, 4, 192:], phases)
        self.assertFalse(state[1].any())
        high[0] = 0
        write(*args, 1, .9, selected.ctypes.data)
        self.assertEqual(selected[0], 1)
        self.assertFalse(state[1].any())
