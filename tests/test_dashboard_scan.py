import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from dashboard import scan  # noqa: E402


def write(path, size, executable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    if executable:
        os.chmod(path, 0o755)
    return path


class TopLevelWeightsTests(unittest.TestCase):
    def test_weights_outside_bin_count_toward_their_family(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write(root / "bin" / "minilm" / "minilm", 10, executable=True)
            write(root / "bin" / "minilm" / "minilm.metallib", 20)
            write(root / "bin" / "rwkv7" / "rwkv7_backend", 10, executable=True)
            write(root / "weights" / "all-MiniLM-L6-v2.aot", 90_261_568)
            write(root / "weights" / "rwkv7-1.5b-20260805-fp16.aot", 123)
            write(root / "weights" / "unmapped.aot", 999)
            by_name = {model["name"]: model for model in scan.models(root)}
            self.assertEqual(by_name["minilm"]["aot_bytes"], 90_261_568)
            self.assertEqual(by_name["minilm"]["aot"], 1)
            self.assertEqual(by_name["minilm"]["programs"], 1)
            self.assertEqual(by_name["rwkv7"]["aot_bytes"], 123)
            self.assertNotIn("unmapped", by_name)
            # The standalone weights listing is unchanged.
            self.assertEqual(len(scan.moirae(root)["weights"]), 3)

    def test_weights_symlink_counts_the_targets_size_as_linked(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write(root / "bin" / "minilm" / "minilm", 10, executable=True)
            target = write(root / "elsewhere" / "all-MiniLM-L6-v2.aot", 456)
            (root / "weights").mkdir()
            os.symlink(target, root / "weights" / "all-MiniLM-L6-v2.aot")
            (model,) = scan.models(root)
            self.assertEqual(model["name"], "minilm")
            self.assertEqual(model["aot_bytes"], 456)
            self.assertEqual(model["linked"], 1)


if __name__ == "__main__":
    unittest.main()