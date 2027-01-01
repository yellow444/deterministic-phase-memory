"""Run with the optional CPU build of PyTorch."""
import unittest

from memory.version_cube import VersionCube


class CubeTest(unittest.TestCase):
    def test_version_gate(self):
        cube = VersionCube(1)
        self.assertTrue(cube.apply_checked(5, 1, 42, 3).item())
        self.assertTrue(cube.apply_checked(5, 1, 42, 3).item())
        self.assertFalse(cube.apply_checked(5, 1, 43, 3).item())
        self.assertEqual(cube.resonate(5, "cpu").tolist(), [[42, 1, 3]])
        cube.apply(5, 2, -1, -1)
        self.assertFalse(cube.apply_checked(5, 1, 42, 3).item())
        self.assertEqual(cube.read(5).tolist(), [[-1, -1, -1]])
        self.assertEqual(cube.resonate(5, "cpu").tolist(), [[-1, -1, -1]])
