"""Wrapper around the local inference backend, driven by the tiered KV engine.

Three backends are available:

    mock          deterministic stand-in, no model and no dependencies
    llama-cpp     ``llama-cpp-python`` in-process bindings (CPU)
    server        an already running ``llama.cpp`` HTTP server (``/completion``)

The mock backend is for wiring, benchmarks and CI — it does not run a model, and
it reports ``ttft_ms=None`` because there is no real time-to-first-token to
measure. Use ``--backend llama-cpp --model path\\to\\model.gguf`` for real runs.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from .block_manager import BlockManager, Policy
from .compressor import DEFAULT_KV_BYTES_PER_TOKEN
from .monitor import BudgetConfig, BudgetMonitor
from .rehydrator import ColdStore


def estimate_tokens(text: str, chars_per_token: float = 4.0) -> int:
    """Rough token count used only when no real tokenizer is available."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / chars_per_token))


@dataclass(frozen=True)
class GenerationResult:
    text: str
    ttft_ms: float | None = None


class InferenceBackend(Protocol):
    name: str

    def generate(self, prompt: str, max_tokens: int) -> GenerationResult: ...

    def token_count(self, text: str) -> int: ...

    def close(self) -> None: ...


class MockBackend:
    """Deterministic backend: no model, no network, no latency to measure."""

    name = "mock"

    def generate(self, prompt: str, max_tokens: int) -> GenerationResult:
        n = self.token_count(prompt)
        text = (
            f"[mock backend] received a {n}-token prompt and was asked for up to "
            f"{max_tokens} tokens. Install llama-cpp-python and pass --model to "
            "run a real model."
        )
        return GenerationResult(text=text, ttft_ms=None)

    def token_count(self, text: str) -> int:
        return estimate_tokens(text)

    def close(self) -> None:
        return None


class LlamaCppBackend:
    """In-process llama.cpp via ``llama-cpp-python``."""

    name = "llama-cpp"

    def __init__(
        self,
        model_path: str | Path,
        n_ctx: int = 4096,
        n_threads: int | None = None,
        verbose: bool = False,
    ) -> None:
        try:
            import llama_cpp
        except ImportError as exc:
            raise RuntimeError(
                "llama-cpp-python is not installed. Install it with "
                "`pip install llama-cpp-python` (CPU build), or run the mock "
                "backend with --backend mock."
            ) from exc

        model_file = Path(model_path)
        if not model_file.is_file():
            raise FileNotFoundError(f"model file not found: {model_file}")

        kwargs: dict[str, object] = {
            "model_path": str(model_file),
            "n_ctx": int(n_ctx),
            "verbose": bool(verbose),
        }
        if n_threads:
            kwargs["n_threads"] = int(n_threads)
        self._llm = llama_cpp.Llama(**kwargs)

    def generate(self, prompt: str, max_tokens: int) -> GenerationResult:
        started = time.perf_counter()
        first: float | None = None
        pieces: list[str] = []
        for chunk in self._llm(
            prompt, max_tokens=int(max_tokens), echo=False, stream=True
        ):
            if first is None:
                first = time.perf_counter()
            piece = chunk["choices"][0].get("text", "")
            if piece:
                pieces.append(piece)
        if first is None:
            first = time.perf_counter()
        return GenerationResult(
            text="".join(pieces), ttft_ms=(first - started) * 1000.0
        )

    def token_count(self, text: str) -> int:
        try:
            return len(self._llm.tokenize(text.encode("utf-8"), add_bos=False))
        except Exception:  # noqa: BLE001 - tokenizer is best-effort
            return estimate_tokens(text)

    def close(self) -> None:
        self._llm = None  # type: ignore[assignment]


class LlamaServerBackend:
    """An already running ``llama.cpp`` server (``llama-server``)."""

    name = "server"

    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)

    def generate(self, prompt: str, max_tokens: int) -> GenerationResult:
        payload = json.dumps(
            {"prompt": prompt, "n_predict": int(max_tokens), "stream": False}
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/completion",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"could not reach a llama.cpp server at {self.base_url}: {exc}. "
                "Start it with `llama-server -m model.gguf -c 4096`."
            ) from exc
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return GenerationResult(text=body.get("content", ""), ttft_ms=elapsed_ms)

    def token_count(self, text: str) -> int:
        payload = json.dumps({"content": text}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/tokenize",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            return len(body.get("tokens", []))
        except Exception:  # noqa: BLE001 - fall back to the character heuristic
            return estimate_tokens(text)

    def close(self) -> None:
        return None


def build_backend(
    kind: str = "auto",
    model_path: str | Path | None = None,
    server_url: str | None = None,
    n_ctx: int = 4096,
    n_threads: int | None = None,
) -> InferenceBackend:
    """Resolve ``--backend`` into a concrete backend instance."""
    kind = (kind or "auto").lower()
    if kind == "mock":
        return MockBackend()
    if kind in ("llama-cpp", "llama_cpp", "llamacpp"):
        if model_path is None:
            raise ValueError("--model is required for the llama-cpp backend")
        return LlamaCppBackend(model_path, n_ctx=n_ctx, n_threads=n_threads)
    if kind == "server":
        return LlamaServerBackend(server_url or "http://127.0.0.1:8080")
    if kind == "auto":
        if server_url:
            return LlamaServerBackend(server_url)
        if model_path:
            try:
                return LlamaCppBackend(model_path, n_ctx=n_ctx, n_threads=n_threads)
            except RuntimeError:
                pass  # llama-cpp-python missing: fall through to mock
        return MockBackend()
    raise ValueError(
        f"unknown backend {kind!r}; expected one of auto, mock, llama-cpp, server"
    )


@dataclass
class SessionMetrics:
    """Per-session accounting, all of it read from the live engine."""

    backend: str
    prompt_tokens: int
    generated_tokens: int
    peak_rss_mb: float
    ttft_ms: float | None
    kv_ram_mb: float
    kv_disk_mb: float
    compressions: int
    demotions: int
    rehydrations: int
    dropped_blocks: int
    unrelieved_pressure: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


class AdaptiveKVRunner:
    """Drives a local model while the block manager keeps RAM inside budget."""

    def __init__(
        self,
        config: BudgetConfig | None = None,
        *,
        config_path: str | Path | None = None,
        policy: "Policy | str" = Policy.ADAPTIVE,
        block_tokens: int = 256,
        bytes_per_token: int = DEFAULT_KV_BYTES_PER_TOKEN,
        context_window_tokens: int | None = 2048,
        backend: str = "auto",
        model_path: str | Path | None = None,
        server_url: str | None = None,
        n_ctx: int = 4096,
        n_threads: int | None = None,
        monitor: BudgetMonitor | None = None,
        cold_store: ColdStore | None = None,
    ) -> None:
        if config is None:
            config = BudgetConfig.from_yaml(config_path)
        self.config = config
        self.monitor = monitor if monitor is not None else BudgetMonitor(config)
        self.cold_store = (
            cold_store if cold_store is not None else ColdStore(config.cold_store_dir)
        )
        self.manager = BlockManager(
            config,
            policy=policy,
            monitor=self.monitor,
            block_tokens=block_tokens,
            bytes_per_token=bytes_per_token,
            context_window_tokens=context_window_tokens,
            cold_store=self.cold_store,
        )
        self.backend = build_backend(
            backend,
            model_path=model_path,
            server_url=server_url,
            n_ctx=n_ctx,
            n_threads=n_threads,
        )
        self.prompt_tokens = 0
        self.generated_tokens = 0
        self.last_ttft_ms: float | None = None

    # ------------------------------------------------------------------
    def generate(self, prompt: str, max_tokens: int = 128) -> str:
        """Register the prompt, run the model, register the completion."""
        prompt_tokens = self.backend.token_count(prompt)
        self.prompt_tokens += prompt_tokens
        self.manager.append(prompt_tokens)
        self.manager.step()

        result = self.backend.generate(prompt, max_tokens)
        self.last_ttft_ms = result.ttft_ms

        generated = self.backend.token_count(result.text)
        self.generated_tokens += generated
        self.manager.append(generated)
        self.manager.step()
        return result.text

    def recall(self, token_index: int) -> bool:
        """Ask for an old token again — rehydrates a cold block if needed."""
        return self.manager.recall(token_index)

    def metrics(self) -> SessionMetrics:
        stats = self.manager.stats()
        return SessionMetrics(
            backend=self.backend.name,
            prompt_tokens=self.prompt_tokens,
            generated_tokens=self.generated_tokens,
            peak_rss_mb=round(self.monitor.peak_rss_mb, 1),
            ttft_ms=None if self.last_ttft_ms is None else round(self.last_ttft_ms, 1),
            kv_ram_mb=float(stats["kv_mb"]),
            kv_disk_mb=float(stats["cold_mb"]),
            compressions=int(stats["compressions"]),
            demotions=int(stats["demotions"]),
            rehydrations=int(stats["rehydrations"]),
            dropped_blocks=int(stats["dropped"]),
            unrelieved_pressure=int(stats["unrelieved_pressure"]),
        )

    def close(self) -> None:
        self.backend.close()

    def __enter__(self) -> "AdaptiveKVRunner":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a prompt through the Adaptive-KV tiered cache engine."
    )
    parser.add_argument("--prompt", required=True, help="prompt to send to the model")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--config", default="configs/cache_budget.yaml")
    parser.add_argument(
        "--policy", default="adaptive", choices=[p.value for p in Policy]
    )
    parser.add_argument("--block-tokens", type=int, default=256)
    parser.add_argument(
        "--kv-bytes-per-token",
        type=int,
        default=DEFAULT_KV_BYTES_PER_TOKEN,
        help="FP16 KV bytes per token for the loaded model",
    )
    parser.add_argument("--context-window", type=int, default=2048)
    parser.add_argument(
        "--backend", default="auto", choices=["auto", "mock", "llama-cpp", "server"]
    )
    parser.add_argument("--model", default=None, help="path to a .gguf file")
    parser.add_argument("--server-url", default=None)
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args(argv)

    runner = AdaptiveKVRunner(
        config_path=args.config,
        policy=args.policy,
        block_tokens=args.block_tokens,
        bytes_per_token=args.kv_bytes_per_token,
        context_window_tokens=args.context_window,
        backend=args.backend,
        model_path=args.model,
        server_url=args.server_url,
        n_ctx=args.n_ctx,
        n_threads=args.threads,
    )
    try:
        print(f"backend: {runner.backend.name}")
        text = runner.generate(args.prompt, args.max_tokens)
        print("\n--- completion ---")
        print(text.strip())
        print("\n--- session metrics ---")
        for key, value in runner.metrics().as_dict().items():
            print(f"{key:20s}: {value}")
        print("\n--- block manager ---")
        print(runner.manager.report())
    finally:
        runner.close()
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
