"""Block quantization helpers: FP16 -> Q8_0 / Q4_0.

The block layouts mirror llama.cpp so the byte accounting in the budget monitor
matches what a llama.cpp KV cache would actually allocate:

    precision   bytes per 32-element block            bytes / element
    ---------   ----------------------------          ---------------
    fp16        32 x 2                               2.0000
    q8_0        32 x int8 + 1 x fp16 scale = 34      1.0625
    q4_0        16 x packed nibbles + 1 x fp16 = 18  0.5625

Q8_0 uses a symmetric scale of ``max(|x|) / 127``. Q4_0 uses llama.cpp's
signed scale ``d = x[argmax(|x|)] / -8`` with the quantized values offset by 8
and packed two per byte (low nibble first). Both are per-32-element, so a
tensor is zero-padded up to the next block boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

BLOCK_SIZE = 32

#: Bytes of storage per element, including per-block scale overhead.
_BYTES_PER_ELEMENT = {
    "fp16": 2.0,
    "q8_0": 34.0 / BLOCK_SIZE,
    "q4_0": 18.0 / BLOCK_SIZE,
}

SUPPORTED_PRECISIONS = tuple(_BYTES_PER_ELEMENT)

#: FP16 KV bytes per token for a 7B-class model without grouped-query attention
#: (32 layers x 32 heads x 128 head_dim x 2 tensors x 2 bytes). Override it to
#: match whichever checkpoint the session actually loads.
DEFAULT_KV_BYTES_PER_TOKEN = 524_288


def bytes_per_element(precision: str) -> float:
    """Storage cost of one element at ``precision`` (scales included)."""
    try:
        return _BYTES_PER_ELEMENT[precision]
    except KeyError:
        raise ValueError(
            f"unknown precision {precision!r}; expected one of {SUPPORTED_PRECISIONS}"
        ) from None


def estimate_bytes(n_elements: int, precision: str) -> int:
    """Bytes needed to hold ``n_elements`` at ``precision``, without allocating."""
    return int(round(int(n_elements) * bytes_per_element(precision)))


def compression_ratio(src: str, dst: str) -> float:
    """How many times smaller ``dst`` is than ``src`` (1.0 = no saving)."""
    return bytes_per_element(src) / bytes_per_element(dst)

def kv_block_bytes(
    tokens: int, precision: str, bytes_per_token_fp16: int = DEFAULT_KV_BYTES_PER_TOKEN
) -> int:
    """RAM cost of ``tokens`` of KV cache at ``precision`` for a given model.

    A KV token is not a single float — it is ``2 x layers x kv_heads x head_dim``
    values — so the model-dependent FP16 bytes-per-token is supplied by the
    caller and scaled by the precision ratio.
    """
    ratio = bytes_per_element(precision) / bytes_per_element("fp16")
    return int(round(int(tokens) * float(bytes_per_token_fp16) * ratio))


def _pad_to_blocks(arr: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    pad = (-arr.size) % BLOCK_SIZE
    if pad:
        arr = np.concatenate([arr, np.zeros(pad, dtype=np.float32)])
    return arr


@dataclass(frozen=True)
class QuantizedBlock:
    """A tensor stored at one precision, with its original logical shape."""

    precision: str
    shape: tuple[int, ...]
    data: np.ndarray
    scales: np.ndarray | None
    n_elements: int

    @property
    def nbytes(self) -> int:
        total = self.data.nbytes
        if self.scales is not None:
            total += self.scales.nbytes
        return int(total)

    def dequantize(self) -> np.ndarray:
        """Reconstruct the tensor as float32 with the original shape."""
        if self.precision == "fp16":
            flat = self.data.astype(np.float32)
        elif self.precision == "q8_0":
            flat = self.data.astype(np.float32) * self.scales.astype(np.float32)[:, None]
            flat = flat.ravel()
        elif self.precision == "q4_0":
            packed = self.data
            n_blocks = packed.shape[0]
            q = np.empty((n_blocks, BLOCK_SIZE), dtype=np.uint8)
            q[:, 0::2] = packed & 0x0F
            q[:, 1::2] = packed >> 4
            flat = (q.astype(np.float32) - 8.0) * self.scales.astype(np.float32)[:, None]
            flat = flat.ravel()
        else:  # pragma: no cover - guarded by quantize()
            raise ValueError(f"cannot dequantize precision {self.precision!r}")
        return flat[: self.n_elements].reshape(self.shape).astype(np.float32)


def quantize(tensor: Any, precision: str) -> QuantizedBlock:
    """Quantize a tensor to ``precision``. ``fp16`` is a lossy cast, not a no-op."""
    if precision not in _BYTES_PER_ELEMENT:
        raise ValueError(
            f"unknown precision {precision!r}; expected one of {SUPPORTED_PRECISIONS}"
        )
    arr = np.asarray(tensor, dtype=np.float32)
    shape = tuple(arr.shape)
    n_elements = int(arr.size)
    flat = _pad_to_blocks(arr)

    if precision == "fp16":
        return QuantizedBlock(
            precision="fp16",
            shape=shape,
            data=flat.astype(np.float16),
            scales=None,
            n_elements=n_elements,
        )

    blocks = flat.reshape(-1, BLOCK_SIZE)

    if precision == "q8_0":
        amax = np.abs(blocks).max(axis=1)
        d = np.where(amax > 0, amax / 127.0, 0.0).astype(np.float32)
        inv = np.divide(1.0, d, out=np.zeros_like(d), where=d > 0)
        q = np.clip(np.rint(blocks * inv[:, None]), -127, 127).astype(np.int8)
        return QuantizedBlock(
            precision="q8_0",
            shape=shape,
            data=q,
            scales=d.astype(np.float16),
            n_elements=n_elements,
        )

    # q4_0: scale is signed, taken from the element with the largest magnitude.
    idx = np.argmax(np.abs(blocks), axis=1)
    peak = np.take_along_axis(blocks, idx[:, None], axis=1).ravel()
    d = np.where(peak != 0, peak / -8.0, 0.0).astype(np.float32)
    inv = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)
    q = np.clip(np.rint(blocks * inv[:, None]) + 8.0, 0, 15).astype(np.uint8)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    return QuantizedBlock(
        precision="q4_0",
        shape=shape,
        data=packed,
        scales=d.astype(np.float16),
        n_elements=n_elements,
    )


def reconstruction_error(source: Any, block: QuantizedBlock) -> float:
    """Relative L2 error between the source tensor and its round-trip."""
    ref = np.asarray(source, dtype=np.float32).ravel()
    got = block.dequantize().ravel()
    denom = float(np.linalg.norm(ref))
    if denom == 0.0:
        return 0.0
    return float(np.linalg.norm(ref - got) / denom)


def cosine_similarity(source: Any, block: QuantizedBlock) -> float:
    """Cosine similarity between the source tensor and its round-trip."""
    ref = np.asarray(source, dtype=np.float32).ravel()
    got = block.dequantize().ravel()
    denom = float(np.linalg.norm(ref) * np.linalg.norm(got))
    if denom == 0.0:
        return 1.0
    return float(np.dot(ref, got) / denom)
