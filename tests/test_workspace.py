"""A packaging smoke test, not a neural-network accuracy test."""
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

class WorkspaceTest(unittest.TestCase):
    def test_package_import(self):
        import mechanical3d
        import mechanical3d.geometry
        self.assertEqual(mechanical3d.__version__, "0.1.0")

if __name__ == "__main__":
    unittest.main()
