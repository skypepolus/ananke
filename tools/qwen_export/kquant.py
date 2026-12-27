"""Streaming K-quant policy and worker client for BF16 matrix chunks."""

import subprocess

import numpy as np


GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q6_K = 14
BLOCK_VALUES = 256
BLOCK_BYTES = {
    GGML_TYPE_Q4_K: 144,
    GGML_TYPE_Q6_K: 210,
}
TYPE_NAME = {
    GGML_TYPE_Q4_K: "q4_k",
    GGML_TYPE_Q6_K: "q6_k",
}

KEEP = (
    "norm.weight",
    "kv_b.weight",
    "router.weight",
    "router.bias",
    "ssm_alpha.weight",
    "ssm_beta.weight",
)
WIDE = (
    "attn_v.weight",
    "attn.v.weight",
    "ffn_down.weight",
    ".down.weight",
    ".out.weight",
)


def _more_bits(layer, layers):
    return (
        layer < layers // 8
        or layer >= 7 * layers // 8
        or (layer - layers // 8) % 3 == 2
    )


def tensor_type(name, values, layers, has_output=True):
    """The exact Q4_K_M policy in moirae_quantize / ananke_kquant."""
    if values % BLOCK_VALUES:
        return GGML_TYPE_F16
    if name.endswith(KEEP):
        return GGML_TYPE_F16
    if name == "output.weight" or (not has_output and name == "token_embd.weight"):
        return GGML_TYPE_Q6_K
    if name.startswith("blk."):
        separator = name.find(".", 4)
        if separator >= 4:
            layer = int(name[4:separator])
            if _more_bits(layer, layers) and name.endswith(WIDE):
                return GGML_TYPE_Q6_K
    return GGML_TYPE_Q4_K


def stored_bytes(type_id, values):
    if type_id in BLOCK_BYTES:
        if values % BLOCK_VALUES:
            raise ValueError("K-quant tensors require a multiple of 256 values")
        return values // BLOCK_VALUES * BLOCK_BYTES[type_id]
    if type_id == GGML_TYPE_F16:
        return values * 2
    if type_id == GGML_TYPE_F32:
        return values * 4
    raise ValueError("unsupported tensor type %d" % type_id)


def write_quantized(destination, chunks, values, type_id, quantizer):
    """Stream FP32 chunks, rounded to FP16, through moirae_quantize."""
    if type_id not in TYPE_NAME:
        raise ValueError("not a K-quant tensor type: %d" % type_id)
    if not quantizer:
        raise ValueError("Q4_K_M conversion needs moirae_quantize")
    destination.flush()
    process = subprocess.Popen(
        [str(quantizer), "--stream", TYPE_NAME[type_id], "--values", str(values)],
        stdin=subprocess.PIPE,
        stdout=destination,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    supplied = 0
    try:
        for chunk in chunks:
            chunk = np.asarray(chunk, dtype="<f2")
            supplied += chunk.size
            if supplied > values:
                raise ValueError("K-quant producer wrote too many values")
            process.stdin.write(chunk.tobytes(order="C"))
        process.stdin.close()
        error = process.stderr.read() if process.stderr is not None else b""
        status = process.wait()
    except BaseException:
        if process.poll() is None:
            process.kill()
        process.wait()
        if process.stderr is not None:
            process.stderr.close()
        raise
    if process.stderr is not None:
        process.stderr.close()
    if supplied != values:
        raise ValueError("K-quant producer wrote %d values, expected %d" %
                         (supplied, values))
    if status:
        raise RuntimeError("K-quant stream failed: %s" %
                           error.decode("utf-8", "replace").strip()[-400:])
    destination.flush()
    return stored_bytes(type_id, values)
