"""tools/qwen35_export/video_reference.py against Hugging Face's Qwen3VLVideoProcessor and Qwen3VLProcessor:
the same frames, sizes, patches and time text. Needs the Qwen3.8 checkpoint's configuration files (the model
directory under ~/.moirae/models) and torchvision."""
import re
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
    from transformers import AutoProcessor
    from transformers.video_utils import VideoMetadata
    import torchvision  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest(f"needs numpy, Pillow, transformers and torchvision: {error}")

sys.path.insert(0, "tools/qwen35_export")
import video_reference as reference  # noqa: E402

MODEL = Path.home() / ".moirae/models/qwen3.8-27b"

CASES = [  # frames, height, width, fps
    (30, 300, 400, 30.0), (125, 360, 640, 25.0), (61, 1080, 1920, 30.0), (7, 50, 70, 10.0), (90, 200, 2000, 30.0),
    (3, 64, 64, 30.0), (2, 96, 128, 24.0), (400, 480, 480, 30.0), (1000, 720, 1280, 25.0), (45, 31, 4000, 15.0),
]


def resize(frame, height, width):
    return np.asarray(Image.fromarray(frame).resize((width, height), Image.BICUBIC))


@unittest.skipUnless((MODEL / "video_preprocessor_config.json").exists(), "the Qwen3.8 model directory is not installed")
class VideoReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
        cls.video = cls.processor.video_processor
        cls.rng = np.random.default_rng(5)

    def frames(self, count, height, width):
        # Smooth content with a little noise: a video is not white noise, and resizing noise is the hardest case.
        base = self.rng.integers(0, 256, (count, max(height // 8, 2), max(width // 8, 2), 3), dtype=np.uint8)
        out = np.stack([np.asarray(Image.fromarray(b).resize((width, height), Image.BILINEAR)) for b in base])
        return np.clip(out.astype(int) + self.rng.integers(-8, 9, out.shape), 0, 255).astype(np.uint8)

    def process(self, frames, fps, **options):
        metadata = VideoMetadata(total_num_frames=len(frames), fps=fps, duration=len(frames) / fps, frames_indices=None)
        return self.video(videos=[frames], video_metadata=[metadata], return_tensors="np",
                          cap_pixels_per_frame=True, return_metadata=True, **options)

    def test_frames_sizes_and_grids_are_the_processors(self):
        for total, height, width, fps in CASES:
            if total < 2:
                continue
            with self.subTest(frames=total, size=(height, width), fps=fps):
                frames = self.rng.integers(0, 256, (total, min(height, 64), min(width, 64), 3), dtype=np.uint8)
                out = self.process(frames, fps)
                indices = reference.sample_indices(total, fps)
                np.testing.assert_array_equal(indices, out["video_metadata"][0].frames_indices)
                # The size depends on the original dimensions, which the small stand-ins above do not have.
                new_height, new_width = reference.frame_size(len(indices), min(height, 64), min(width, 64))
                self.assertEqual(out["video_grid_thw"][0].tolist(),
                                 [(len(indices) + 1) // 2, new_height // 16, new_width // 16])

    def test_the_size_of_large_frames_is_the_processors(self):
        for total, height, width, fps in ((30, 300, 400, 30.0), (125, 360, 640, 25.0), (61, 1080, 1920, 30.0),
                                          (90, 200, 2000, 30.0), (60, 2160, 3840, 30.0), (240, 270, 480, 24.0)):
            with self.subTest(frames=total, size=(height, width)):
                frames = np.zeros((total, height, width, 3), np.uint8)
                out = self.process(frames, fps, do_sample_frames=True)
                n = len(reference.sample_indices(total, fps))
                new_height, new_width = reference.frame_size(n, height, width)
                self.assertEqual(out["video_grid_thw"][0].tolist(), [(n + 1) // 2, new_height // 16, new_width // 16])

    def test_patches_of_resized_frames_are_the_processors(self):
        for count, height, width in ((4, 64, 96), (5, 32, 32), (8, 128, 64)):
            with self.subTest(frames=count, size=(height, width)):
                frames = self.frames(count, height, width)
                out = self.video(videos=[frames], video_metadata=[VideoMetadata(
                    total_num_frames=count, fps=count, duration=1.0, frames_indices=None)], return_tensors="np",
                    do_resize=False, do_sample_frames=False)
                mine = reference.patchify(frames).reshape(-1, 1536)
                np.testing.assert_allclose(out["pixel_values_videos"], mine, rtol=0, atol=1e-6)

    def test_a_whole_video_agrees_within_the_resampling_rounding(self):
        for total, height, width, fps in ((30, 300, 400, 30.0), (62, 270, 480, 24.0), (16, 500, 300, 8.0)):
            with self.subTest(frames=total, size=(height, width)):
                frames = self.frames(total, height, width)
                out = self.process(frames, fps, do_sample_frames=True)
                indices = reference.sample_indices(total, fps)
                patches, (grid_h, grid_w), seconds = reference.prepare(frames[indices], indices, fps, resize)
                self.assertEqual(out["video_grid_thw"][0].tolist(), [len(patches), grid_h, grid_w])
                theirs = out["pixel_values_videos"].reshape(patches.shape)
                # Torchvision's 8-bit resampling differs from Pillow's by a level in a few pixels (2/255 / 0.5).
                self.assertLess(np.abs(theirs - patches).max(), 0.02)
                self.assertLess((np.abs(theirs - patches) > 1e-6).mean(), 0.02)

    def test_the_text_between_groups_is_the_processors(self):
        for total, height, width, fps in ((30, 300, 400, 30.0), (125, 360, 640, 25.0), (7, 50, 70, 10.0)):
            with self.subTest(frames=total):
                frames = np.zeros((total, height, width, 3), np.uint8)
                metadata = VideoMetadata(total_num_frames=total, fps=fps, duration=total / fps, frames_indices=None)
                messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "Go."}]}]
                text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
                out = self.processor(text=[text], videos=[frames], video_metadata=[metadata], return_tensors="np",
                                     videos_kwargs={"cap_pixels_per_frame": True, "do_sample_frames": True})
                decoded = self.processor.tokenizer.decode(out["input_ids"][0], skip_special_tokens=False)
                indices = reference.sample_indices(total, fps)
                times = [reference.time_text(s) for s in reference.timestamps(indices, fps)]
                self.assertEqual(re.findall(r"<[0-9.]+ seconds>", decoded), times)
                pads = out["input_ids"][0].tolist().count(248057)
                n = len(indices)
                new_height, new_width = reference.frame_size(n, height, width)
                self.assertEqual(pads, ((n + 1) // 2) * (new_height // 32) * (new_width // 32))
                # <|vision_start|> <t> <|vision_start|> pads <|vision_end|> <t> ... <|vision_end|>
                self.assertTrue(decoded.split("<|im_start|>user\n")[1].startswith("<|vision_start|><"))


if __name__ == "__main__":
    unittest.main()
