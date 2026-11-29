#!/usr/bin/env python3
"""How Qwen3.8 reads a video, in NumPy: which frames are taken, what size they are resized to, how pairs of
frames become patches and what text stands between the groups of patches.

This is the specification the input frontend's C code (moirae/engines/qwen3.5/frontend/qwen3_5_video_prep.c) is
checked against, and it is itself checked against Hugging Face's Qwen3VLVideoProcessor
(tests/test_qwen35_video.py). The model sees a video as a series of pictures, one for every two sampled frames
(the temporal patch), each preceded by its time in text:

    <|vision_start|><0.5 seconds><|vision_start|><|video_pad|> x n <|vision_end|><1.5 seconds>...<|vision_end|>

It is the processor's `cap_pixels_per_frame=True` behaviour (the one qwen-vl-utils has): no frame is given more
than `max_video_tokens` merged patches, and the frames share `longest_edge` pixels in all.

Decoding is not part of this: the frames are RGB uint8 arrays [frames, height, width, 3] as a decoder gives them.
"""

import math

import numpy as np

PATCH = 16
MERGE = 2
TEMPORAL = 2
FACTOR = PATCH * MERGE

# The checkpoint's video_preprocessor_config.json and the processor's defaults.
FPS = 2.0
MIN_FRAMES = 4
MAX_FRAMES = 768
MAX_VIDEO_TOKENS = 768
SHORTEST_EDGE = 4096
LONGEST_EDGE = 25165824


def sample_indices(total_frames, video_fps, fps=FPS, min_frames=MIN_FRAMES, max_frames=MAX_FRAMES):
    """The frames taken: `fps` of them a second, between min_frames and max_frames, spread evenly over the video."""
    wanted = int(total_frames / video_fps * fps)
    wanted = min(max(wanted, min_frames), max_frames, total_frames)
    # numpy rounds halves to even, which is what the processor does.
    return np.linspace(0, total_frames - 1, wanted).round().astype(np.int64)


def frame_size(num_frames, height, width, max_video_tokens=MAX_VIDEO_TOKENS, shortest_edge=SHORTEST_EDGE,
               longest_edge=LONGEST_EDGE):
    """The (height, width) each of `num_frames` frames is resized to."""
    if num_frames < TEMPORAL:
        raise ValueError(f"a video needs at least {TEMPORAL} frames, got {num_frames}")
    frame_cap = max_video_tokens * FACTOR * FACTOR
    per_frame = max(min(frame_cap, longest_edge // num_frames), int(shortest_edge * 1.05))
    max_pixels, min_pixels = per_frame * num_frames, shortest_edge
    if height < FACTOR or width < FACTOR:
        scale = max(FACTOR / height, FACTOR / width)
        height, width = int(height * scale), int(width * scale)
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    new_height = round(height / FACTOR) * FACTOR
    new_width = round(width / FACTOR) * FACTOR
    padded = round(num_frames / TEMPORAL) * TEMPORAL
    if padded * new_height * new_width > max_pixels:
        beta = math.sqrt(num_frames * height * width / max_pixels)
        new_height = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
        new_width = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
    elif padded * new_height * new_width < min_pixels:
        beta = math.sqrt(min_pixels / (num_frames * height * width))
        new_height = math.ceil(height * beta / FACTOR) * FACTOR
        new_width = math.ceil(width * beta / FACTOR) * FACTOR
    return new_height, new_width


def timestamps(indices, video_fps):
    """The time of each group of two frames: the average of the two frames' times (the last frame is repeated
    when the number of frames is odd)."""
    indices = list(int(i) for i in indices)
    while len(indices) % TEMPORAL:
        indices.append(indices[-1])
    seconds = [i / video_fps for i in indices]
    return [(seconds[i] + seconds[i + TEMPORAL - 1]) / 2 for i in range(0, len(seconds), TEMPORAL)]


def time_text(seconds):
    return f"<{seconds:.1f} seconds>"


def patchify(frames):
    """Patches of resized frames [n, H, W, 3] uint8, a pair of frames to a patch: [groups, grid_h * grid_w,
    3 * 2 * 16 * 16] float32, normalized, the patches of a group in the tower's 2x2-block order. An odd last
    frame is repeated."""
    frames = np.asarray(frames)
    if len(frames) % TEMPORAL:
        frames = np.concatenate([frames, frames[-1:]])
    n, height, width, _ = frames.shape
    if height % FACTOR or width % FACTOR:
        raise ValueError("the frame size must be a multiple of patch * merge")
    normalized = (frames.astype(np.float32) / 255.0 - 0.5) / 0.5
    grid_h, grid_w = height // PATCH, width // PATCH
    blocks = normalized.reshape(n // TEMPORAL, TEMPORAL, grid_h // MERGE, MERGE, PATCH, grid_w // MERGE, MERGE, PATCH, 3)
    blocks = blocks.transpose(0, 2, 5, 3, 6, 8, 1, 4, 7)  # group, by, bx, my, mx, c, t, y, x
    return np.ascontiguousarray(blocks.reshape(n // TEMPORAL, grid_h * grid_w, 3 * TEMPORAL * PATCH * PATCH))


def prepare(frames, indices, video_fps, resize):
    """Everything for the model from the sampled frames (uint8 [n, h, w, 3]) and their indices in the video:
    (patches [groups, patches, values], (grid_h, grid_w), the time of each group in seconds). `resize` maps
    (frame, height, width) to a resized uint8 frame (Pillow's bicubic)."""
    n, height, width, _ = frames.shape
    new_height, new_width = frame_size(n, height, width)
    resized = np.stack([resize(frame, new_height, new_width) for frame in frames])
    return patchify(resized), (new_height // PATCH, new_width // PATCH), timestamps(indices, video_fps)
