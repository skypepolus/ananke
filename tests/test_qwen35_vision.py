import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError as error:  # optional: the Hugging Face stack
    raise unittest.SkipTest(f"needs numpy, torch, safetensors and transformers: {error}")

TOOLS = Path("tools/qwen35_export")
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, "tools/qwen_export")


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


convert = load("convert_vision_aot")
reference = load("vision_reference")
tiny = load("tiny_checkpoint")


class VisionConverterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        cls.model = tiny.make_vision_checkpoint(root)
        cls.dims = convert.VisionDimensions(json.loads((root / "config.json").read_text()))
        cls.output = root / "vision.aot"
        convert.convert(root, cls.output, chunk_values=4096)
        cls.weights = reference.load_weights(cls.output, cls.dims)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_every_tensor_is_written_in_its_kind_and_shape(self):
        dims = self.dims
        self.assertEqual(len(self.weights), 3 + dims.depth * 12 + 6)
        self.assertEqual(self.weights["v.patch_embd.weight"].shape, (dims.hidden, dims.patch_values))
        self.assertEqual(self.weights["v.merger.fc2.weight"].shape, (dims.out_hidden, dims.merged))
        convolution = self.model.patch_embed.proj.weight.detach().numpy().reshape(dims.hidden, -1)
        np.testing.assert_array_equal(self.weights["v.patch_embd.weight"], convolution)
        np.testing.assert_array_equal(
            self.weights["v.blk.1.attn_qkv.weight"], self.model.blocks[1].attn.qkv.weight.detach().numpy())

    def test_the_reference_tower_matches_hugging_face(self):
        rng = np.random.default_rng(5)
        for grid_h, grid_w, frames in ((4, 6, 1), (6, 4, 1), (2, 2, 1), (4, 4, 2)):
            patches = rng.normal(size=(frames * grid_h * grid_w, self.dims.patch_values)).astype(np.float32)
            with torch.no_grad():
                expected = self.model(torch.from_numpy(patches),
                                      grid_thw=torch.tensor([[frames, grid_h, grid_w]])).pooler_output.numpy()
            actual = reference.encode(patches, grid_h, grid_w, self.weights, self.dims, frames)
            with self.subTest(grid=(frames, grid_h, grid_w)):
                self.assertEqual(actual.shape, expected.shape)
                self.assertLess(np.abs(actual - expected).max(), 2e-4 * np.abs(expected).max() + 1e-5)

    def test_smart_resize_keeps_proportions_inside_the_pixel_limits(self):
        low, high = 65536, 16777216
        self.assertEqual(reference.smart_resize(192, 256, 32, low, high), (224, 320))      # too small: enlarged
        self.assertEqual(reference.smart_resize(1024, 1024, 32, low, high), (1024, 1024))  # already fits
        self.assertEqual(reference.smart_resize(30, 500, 32, low, high), (64, 1056))
        self.assertEqual(reference.smart_resize(9000, 9000, 32, low, high), (4096, 4096))  # too large: reduced
        with self.assertRaises(ValueError):
            reference.smart_resize(10, 3000, 32, low, high)

    def test_patches_are_cut_in_two_by_two_blocks_with_the_frame_repeated(self):
        dims = self.dims
        side = dims.patch * dims.merge
        pixels = np.arange(side * 2 * side * 3, dtype=np.uint8).reshape(side * 2, side, 3)
        patches, grid_h, grid_w = reference.patchify(pixels, dims)
        self.assertEqual((grid_h, grid_w, patches.shape), (4, 2, (8, dims.patch_values)))
        normalized = (pixels.astype(np.float32) / 255.0 - 0.5) / 0.5
        # The second patch in block order is the one to the right of the first.
        first, second = patches[0].reshape(3, 2, 4, 4), patches[1].reshape(3, 2, 4, 4)
        np.testing.assert_allclose(first[:, 0], normalized[0:4, 0:4].transpose(2, 0, 1))
        np.testing.assert_allclose(second[:, 1], normalized[0:4, 4:8].transpose(2, 0, 1))
        np.testing.assert_array_equal(first[:, 0], first[:, 1])
        with self.assertRaises(ValueError):
            reference.patchify(pixels[:, :-1], dims)


if __name__ == "__main__":
    unittest.main()
