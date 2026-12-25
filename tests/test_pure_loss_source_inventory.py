import hashlib
from pathlib import Path
import tempfile
import unittest

from scripts.verify_pure_loss_sources import verify


class SourceInventoryTests(unittest.TestCase):
    def test_normalized_content_missing_and_changed_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "source.py"
            path.write_bytes(b"print('example')\r\n")
            manifest = dict(files=[dict(path="source.py", sha256_lf=hashlib.sha256(b"print('example')\n").hexdigest())])
            self.assertEqual(verify(root, manifest), ([], []))
            path.write_bytes(b"changed\n")
            self.assertEqual(verify(root, manifest), ([], ["source.py"]))
            self.assertEqual(verify(root, manifest, paths_only=True), ([], []))
            path.unlink()
            self.assertEqual(verify(root, manifest), (["source.py"], []))

    def test_inventory_cannot_reference_outside_repository(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "inside"):
                verify(directory, dict(files=[dict(path="../outside.py", sha256_lf="unused")]))
