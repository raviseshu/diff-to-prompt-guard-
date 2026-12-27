"""Tier 2 cold storage: the on-disk KV block pool.

Evicted blocks are written to ``cold_store_dir`` (``.kv_pool`` by default) as a
small header followed by the raw quantized payload, and are read back through
:mod:`mmap` so rehydrating a block never copies the whole pool into RAM.

File layout::

    magic      b"KVBLK01\\n"          8 bytes
    hdr_len    uint32 little-endian   4 bytes
    header     JSON, ``hdr_len`` bytes
    data       header["data_len"] bytes
    scales     header["scales_len"] bytes

A block may also be stored as a *stub* (``data_len == 0``): that records the
block's precision, token count and declared byte size without materialising
synthetic KV vectors. The eviction benchmark uses stubs so it can replay a
4,096-token session in milliseconds; a live session writes real payloads.
"""

from __future__ import annotations

import json
import mmap
import re
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .compressor import QuantizedBlock, estimate_bytes

MAGIC = b"KVBLK01\n"
_HEADER_LEN = struct.Struct("<I")
_SAFE_ID = re.compile(r"[^A-Za-z0-9_.-]")

_NP_DTYPES = {
    "int8": np.int8,
    "uint8": np.uint8,
    "float16": np.float16,
    "float32": np.float32,
}


@dataclass(frozen=True)
class ColdBlock:
    """A block read back from (or written to) the cold pool."""

    block_id: str
    precision: str
    tokens: int
    declared_nbytes: int
    stub: bool
    payload: QuantizedBlock | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.payload.shape if self.payload is not None else ()


@dataclass(frozen=True)
class RehydrationResult:
    """Outcome of a single cold-block recall."""

    block_id: str
    ok: bool
    cold_block: ColdBlock | None = None
    latency_ms: float = 0.0
    reason: str = ""


def _sanitize(block_id: str) -> str:
    safe = _SAFE_ID.sub("_", str(block_id)).strip("._")
    return safe or "block"


class ColdStore:
    """Disk-backed pool for demoted KV blocks."""

    def __init__(self, store_dir: str | Path = "./.kv_pool", enabled: bool = True) -> None:
        self.store_dir = Path(store_dir)
        self.enabled = bool(enabled)
        self.bytes_written = 0
        self.bytes_read = 0
        self.writes = 0
        self.reads = 0
        if self.enabled:
            self.store_dir.mkdir(parents=True, exist_ok=True)

    # -- paths ---------------------------------------------------------
    def path_for(self, block_id: str) -> Path:
        return self.store_dir / f"{_sanitize(block_id)}.kvblk"

    def has(self, block_id: str) -> bool:
        return self.enabled and self.path_for(block_id).is_file()

    def __contains__(self, block_id: str) -> bool:
        return self.has(block_id)

    # -- io ------------------------------------------------------------
    def write(
        self,
        block_id: str,
        *,
        precision: str,
        tokens: int,
        payload: QuantizedBlock | None = None,
        declared_nbytes: int | None = None,
    ) -> int:
        """Persist a block. Returns the number of bytes written.

        With ``payload=None`` a stub is written: metadata plus the declared byte
        size, no vector data. ``declared_nbytes`` lets the caller record the
        model-specific KV size of the block (a KV token is not a single float).
        """
        if not self.enabled:
            return 0

        if payload is not None:
            declared = payload.nbytes
        elif declared_nbytes is not None:
            declared = int(declared_nbytes)
        else:
            declared = estimate_bytes(int(tokens), precision)
        header = {
            "block_id": str(block_id),
            "precision": precision,
            "tokens": int(tokens),
            "declared_nbytes": int(declared),
            "stub": payload is None,
            "shape": list(payload.shape) if payload is not None else [],
            "n_elements": int(payload.n_elements) if payload is not None else 0,
            "data_dtype": payload.data.dtype.name if payload is not None else "",
            "data_shape": list(payload.data.shape) if payload is not None else [],
            "scales_dtype": (
                payload.scales.dtype.name
                if payload is not None and payload.scales is not None
                else ""
            ),
            "scales_shape": (
                list(payload.scales.shape)
                if payload is not None and payload.scales is not None
                else []
            ),
            "data_len": int(payload.data.nbytes) if payload is not None else 0,
            "scales_len": (
                int(payload.scales.nbytes)
                if payload is not None and payload.scales is not None
                else 0
            ),
        }
        blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
        path = self.path_for(block_id)
        tmp = path.with_suffix(".kvblk.tmp")

        written = len(MAGIC) + _HEADER_LEN.size + len(blob)
        with tmp.open("wb") as handle:
            handle.write(MAGIC)
            handle.write(_HEADER_LEN.pack(len(blob)))
            handle.write(blob)
            if payload is not None:
                handle.write(np.ascontiguousarray(payload.data).tobytes())
                written += payload.data.nbytes
                if payload.scales is not None:
                    handle.write(np.ascontiguousarray(payload.scales).tobytes())
                    written += payload.scales.nbytes
        tmp.replace(path)

        self.bytes_written += written
        self.writes += 1
        return written

    def read(self, block_id: str) -> ColdBlock | None:
        """Load a block, mmap-ing the payload. Returns None when absent."""
        if not self.enabled:
            return None
        path = self.path_for(block_id)
        if not path.is_file():
            return None

        with path.open("rb") as handle:
            size = path.stat().st_size
            with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                if mm[: len(MAGIC)] != MAGIC:
                    raise ValueError(f"{path} is not an Adaptive-KV block file")
                offset = len(MAGIC)
                (hdr_len,) = _HEADER_LEN.unpack(mm[offset : offset + _HEADER_LEN.size])
                offset += _HEADER_LEN.size
                header = json.loads(mm[offset : offset + hdr_len].decode("utf-8"))
                offset += hdr_len

                payload: QuantizedBlock | None = None
                data_len = int(header["data_len"])
                scales_len = int(header["scales_len"])
                if data_len and offset + data_len + scales_len <= size:
                    data = np.frombuffer(
                        mm,
                        dtype=_NP_DTYPES[header["data_dtype"]],
                        count=data_len // np.dtype(_NP_DTYPES[header["data_dtype"]]).itemsize,
                        offset=offset,
                    ).copy()
                    data = data.reshape(tuple(header.get("data_shape") or data.shape))
                    offset += data_len
                    scales = None
                    if scales_len:
                        scales = np.frombuffer(
                            mm,
                            dtype=_NP_DTYPES[header["scales_dtype"]],
                            count=scales_len
                            // np.dtype(_NP_DTYPES[header["scales_dtype"]]).itemsize,
                            offset=offset,
                        ).copy()
                        scales = scales.reshape(
                            tuple(header.get("scales_shape") or scales.shape)
                        )
                    payload = QuantizedBlock(
                        precision=header["precision"],
                        shape=tuple(header["shape"]),
                        data=data,
                        scales=scales,
                        n_elements=int(header["n_elements"]),
                    )

        self.bytes_read += size
        self.reads += 1
        return ColdBlock(
            block_id=header["block_id"],
            precision=header["precision"],
            tokens=int(header["tokens"]),
            declared_nbytes=int(header["declared_nbytes"]),
            stub=bool(header["stub"]),
            payload=payload,
        )

    def delete(self, block_id: str) -> bool:
        path = self.path_for(block_id)
        if not path.is_file():
            return False
        path.unlink()
        return True

    def clear(self) -> None:
        if not self.store_dir.is_dir():
            return
        for path in self.store_dir.glob("*.kvblk*"):
            path.unlink(missing_ok=True)

    # -- introspection -------------------------------------------------
    def list_blocks(self) -> list[str]:
        if not self.store_dir.is_dir():
            return []
        return sorted(p.stem for p in self.store_dir.glob("*.kvblk"))

    def disk_bytes(self) -> int:
        if not self.store_dir.is_dir():
            return 0
        return sum(p.stat().st_size for p in self.store_dir.glob("*.kvblk"))

    def __len__(self) -> int:
        return len(self.list_blocks())

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"ColdStore({str(self.store_dir)!r}, blocks={len(self)}, enabled={self.enabled})"


class Rehydrator:
    """Pulls demoted blocks back out of the cold pool, tracking hit rate."""

    def __init__(self, store: ColdStore) -> None:
        self.store = store
        self.hits = 0
        self.misses = 0
        self.total_latency_ms = 0.0

    def rehydrate(self, block_id: str) -> RehydrationResult:
        started = time.perf_counter()
        cold_block = self.store.read(block_id)
        latency_ms = (time.perf_counter() - started) * 1000.0
        self.total_latency_ms += latency_ms

        if cold_block is None:
            self.misses += 1
            return RehydrationResult(
                block_id=block_id,
                ok=False,
                latency_ms=latency_ms,
                reason="not present in cold pool",
            )

        self.hits += 1
        return RehydrationResult(
            block_id=block_id,
            ok=True,
            cold_block=cold_block,
            latency_ms=latency_ms,
        )

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    @property
    def mean_latency_ms(self) -> float:
        total = self.hits + self.misses
        return self.total_latency_ms / total if total else 0.0

    def stats(self) -> dict[str, float | int]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate, 3),
            "mean_latency_ms": round(self.mean_latency_ms, 3),
        }
