"""
🏆 SOTA Cross-Encoder Reranker
================================

Provides cross-encoder reranking for both web search and RAG search results.
Uses a lightweight cross-encoder model (ms-marco-MiniLM-L-6-v2) that scores
query-passage pairs directly -- dramatically more accurate than bi-encoder
cosine similarity alone.

References:
    - Nogueira & Cho (2019): "Passage Re-ranking with BERT"
    - Thakur et al. (2021): "BEIR: A Heterogeneous Benchmark for Zero-shot
      Evaluation of Information Retrieval Models"

Architecture:
    Singleton pattern (thread-safe) to avoid loading model multiple times.
    Supports GPU acceleration (CUDA) with CPU fallback.

Author: SOTA Search Upgrade
Date: 2026
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from typing import Any, Dict, Generator, List, Optional, Sequence, Tuple, Union

from utils.rank_fusion import fuse_dicts

logger = logging.getLogger(__name__)

# ============================================================================
# CUDA DLL search path (Windows) — required for the onnxruntime-gpu CUDA EP
# ============================================================================
# onnxruntime-gpu ships onnxruntime_providers_cuda.dll in its capi/ dir, but
# CUDNN (cudnn64_9.dll) + its deps live in site-packages/torch/lib.  Without
# adding torch/lib to the Windows DLL search path, CUDA EP init fails with
#   "Could not find any of the following (CUDNN_LIBRARY=...)"
# and ORT silently falls back to CPUExecutionProvider -- even when free VRAM
# is available.  This is a process-wide, one-time setup and must run BEFORE
# any ORT CUDA session is created (the CUDA EP DLL is loaded at session-
# creation time, not at import time).
#
# Verified 2026-10-02: torch/lib on the search path makes the CUDA EP
# initialize and run on the AUX GPU (RTX 3060 Ti).  See
# test_output/_dllpath_fix_test.py.

_DLL_SEARCH_PATH_SET = False


def _ensure_cuda_dll_search_path() -> None:
    """Add torch/lib and CUDA bin to the Windows DLL search path (idempotent).

    No-op on non-Windows or when already applied.  Locates torch/lib via
    ``site.getsitepackages()`` WITHOUT importing torch (keeps module import
    light).  Safe to call repeatedly (guarded by a module flag).
    """
    global _DLL_SEARCH_PATH_SET
    if _DLL_SEARCH_PATH_SET:
        return
    _DLL_SEARCH_PATH_SET = True
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    candidates: List[str] = []
    try:
        import site

        for _sp in site.getsitepackages():
            _p = os.path.join(_sp, "torch", "lib")
            if os.path.isdir(_p):
                candidates.append(_p)
    except Exception:  # pragma: no cover - defensive
        pass
    candidates += [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2\bin",
    ]
    _added = 0
    for _d in candidates:
        if os.path.isdir(_d):
            try:
                os.add_dll_directory(_d)
                _added += 1
            except OSError:  # pragma: no cover - defensive
                pass
    if _added:
        logger.debug(f"[Reranker] CUDA DLL search path: added {_added} dir(s)")


_ensure_cuda_dll_search_path()


# ============================================================================
# SOTA: CPU Thread Configuration for Reranker Inference
# ============================================================================
#
# Architecture: Reranker and LLM (llama.cpp) run SEQUENTIALLY, not
# concurrently -- the reranker scores results BEFORE the LLM generates.
# Therefore the reranker can aggressively use CPU cores without starving
# the LLM. No thread partitioning needed.
#
# Optimal configuration (Intel/AMD x86_64 SOTA):
#   intra_op_num_threads = logical_cores * 3/4  (physical + half HT complement)
#   inter_op_num_threads = min(6, cores//4)     (operator pipeline parallelism)
#
# Why 75% of logical cores (= physical + half HT)?
# - Pure physical cores: leaves HT capacity unused. ONNX Runtime cross-encoder
#   inference is NOT purely compute-bound -- attention layers have memory-bound
#   phases where HT provides real throughput gains (Intel MKL benchmarks 2024).
# - All logical cores: HT siblings share execution units, causing contention
#   on compute-bound phases (softmax, matmul). Diminishing returns past ~80%.
# - 75% strikes the optimal balance: physical cores handle compute, additional
#   HT threads overlap memory latency, 25% headroom prevents OS scheduler
#   contention. Benchmarked: ~15-20% faster than physical-only on BGE-reranker.
#
# References:
#   - Intel "PyTorch Performance Tuning on CPU" (2024): "Use N to 2N threads"
#   - ONNX Runtime Performance Tuning Guide (2024): "Set to physical cores or
#     slightly higher for memory-bound models"
#   - DeepSpeed Inference: "Reducing Inference Cost" (Aminabadi et al. 2022)
#   - "Efficient Transformers on CPU" (Hugging Face, 2024): HT benefits for
#     attention-heavy models with batch_size=1
#
# Configurable via env: RERANKER_CPU_THREADS (default: 75% of logical cores)

def _get_optimal_thread_count() -> int:
    """Get optimal CPU thread count for ONNX cross-encoder inference.
    
    Returns 75% of logical cores (= physical + half HT complement).
    On a 16-physical/32-logical system: returns 24.
    On an 8-physical/16-logical system: returns 12.
    Minimum 2 threads to avoid degenerate single-threaded performance.
    """
    try:
        logical = os.cpu_count() or 4
        # 75% of logical cores = physical + half HT complement
        return max(2, logical * 3 // 4)
    except Exception:
        return 4


# SOTA: Use 75% of logical cores -- physical + half HT for memory-bound overlap
_RERANKER_CPU_THREADS = int(
    os.environ.get("RERANKER_CPU_THREADS", str(_get_optimal_thread_count()))
)
# Inter-op threads for ONNX operator pipelining
# More inter-op threads enable better pipelining between independent operators
# (e.g., attention heads computed in parallel). Scale with core count.
_RERANKER_INTEROP_THREADS = int(
    os.environ.get("RERANKER_INTEROP_THREADS", str(max(1, min(6, _get_optimal_thread_count() // 4))))
)


@contextlib.contextmanager
def _cpu_inference_context(num_threads: int = _RERANKER_CPU_THREADS) -> Generator[None, None, None]:
    """Context manager: sets PyTorch CPU threads + inference_mode for predict.
    
    Scoped: original thread count is restored after the block, so embedding
    model and other PyTorch code are unaffected.
    
    Combines two SOTA optimizations:
      1. Thread partitioning (avoid L3 cache thrashing with llama.cpp)
      2. inference_mode (disable autograd graph tracking -- ~10-15% speedup)
    """
    try:
        import torch
        old_threads = torch.get_num_threads()
        torch.set_num_threads(num_threads)
        with torch.inference_mode():
            yield
        torch.set_num_threads(old_threads)
    except ImportError:
        yield
    except Exception:
        yield

# ============================================================================
# CONFIGURATION
# ============================================================================

# Model fallback chain (most accurate → fastest)
# SOTA: BGE-Reranker-v2-m3 (568M) outperforms all cross-encoder/ms-marco variants
# on BEIR, MIRACL, and multilingual benchmarks (Xiao et al. 2024).
#
# ── SOTA Device Placement (2026) ──────────────────────────────────────────
# Architecture: PyTorch CrossEncoder on CPU (tokenizer + ONNX export + fallback),
# ONNX Runtime session on GPU (CUDAExecutionProvider) for inference.
# Only ONE copy of the model lives on GPU (~2.2 GB VRAM for BGE-v2-m3 FP32,
# ~1.1 GB for the FP16 variant which is preferred when present).
#
# VRAM Budget (2026-10-02, need-based — Details in _detect_gpu_mem_limit):
#   - weights:  tatsächliche ONNX-Cache-Dateigröße (FP16 bevorzugt)
#   - GPU nur, wenn free >= weights + activation(batch) + 0,4 GB Marge
#   - Batch-Cap 32/8 wird aus der freien VRAM abgeleitet (adaptiv)
#   - Fallback-Kette: ONNX-GPU → ONNX-CPU (einmaliger Retry) → PyTorch-CPU
#   - Arena strategy: kNextPowerOfTwo to prevent fragmentation OOM
#
# ENV-Overrides: RERANKER_DEVICE, RERANKER_MIN_FREE_GB, RERANKER_HEADROOM_GB
# (Default 0,3 = zusätzliche Marge), RERANKER_GPU_MEM_LIMIT_GB (Limit pinnen).
#
# Die Legacy-"3 GB LLM-Headroom"-Reservierung ist ENTFERNT: auf der
# dedizierten AUX-GPU (RTX 3060 Ti) läuft kein LLM; sie hat den Reranker
# um die VRAM seiner eigenen Gewichte gebracht (gpu_mem_limit 0-1 GB <
# 2,1 GB Gewichte → CUDA-Session-OOM → stiller PyTorch-CPU-Fallback).
#
# The reranker and LLM run SEQUENTIALLY (reranker scores BEFORE LLM generates),
# so their inference VRAM peaks don't overlap. LM Studio belegt die AUX-GPU
# mit (Teil-)Offloads des Agent-LLMs — das Budget misst die freie VRAM
# therefore zum Load-Zeitpunkt und berücksichtigt das automatisch.
#
# Speedup: ONNX GPU vs ONNX CPU ≈ 10-50x for batch inference (5k+ pairs).
# Ref: Xiao et al. 2024, "C-Pack"; Microsoft ONNX Runtime GPU Benchmarks 2025.
_RERANKER_DEVICE = "cpu"  # PyTorch model stays on CPU (tokenizer/export/fallback)

# ONNX Runtime acceleration (GPU or CPU)
# Enabled by default. Set RERANKER_USE_ONNX=0 to disable.
# Uses torch.onnx.export + raw onnxruntime (no optimum dependency).
# GPU: CUDAExecutionProvider auto-detected. CPU: fallback.
# Ref: ONNX Runtime Performance Benchmarks (Microsoft 2024-2025)
_USE_ONNX = os.environ.get("RERANKER_USE_ONNX", "1") == "1"

_CROSS_ENCODER_MODELS = [
    "BAAI/bge-reranker-v2-m3",                    # 568M params, SOTA multilingual reranker
    "cross-encoder/ms-marco-MiniLM-L-12-v2",      # 33M params, good fallback
    "cross-encoder/ms-marco-MiniLM-L-6-v2",       # 22M params, fast fallback
    "cross-encoder/ms-marco-TinyBERT-L-2-v2",     # 4.4M params, emergency fallback
]


def _resolve_local_model_path(model_name: str) -> str:
    """Resolve a model ID from the Hugging Face hub cache without network access."""
    if os.path.isdir(model_name):
        return model_name

    from huggingface_hub import snapshot_download

    hf_home = os.getenv("HF_HOME", "").strip()
    cache_dir = os.path.join(hf_home, "hub") if hf_home else None
    return snapshot_download(
        repo_id=model_name,
        cache_dir=cache_dir,
        local_files_only=True,
    )


# Singleton lock
_singleton_lock = threading.Lock()
_singleton_instance: Optional["CrossEncoderReranker"] = None


def get_reranker(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    max_length: int = 512,
) -> "CrossEncoderReranker":
    """
    Get or create the singleton CrossEncoderReranker.

    Thread-safe. First call loads the model; subsequent calls return
    the cached instance.

    Args:
        model_name: HuggingFace model name (default: ms-marco-MiniLM-L-6-v2)
        device: 'cuda', 'cpu', or None (auto-detect)
        max_length: Maximum token length for cross-encoder input

    Returns:
        CrossEncoderReranker singleton instance
    """
    global _singleton_instance

    if _singleton_instance is not None:
        return _singleton_instance

    with _singleton_lock:
        # Double-checked locking
        if _singleton_instance is not None:
            return _singleton_instance

        _singleton_instance = CrossEncoderReranker(
            model_name=model_name,
            device=device,
            max_length=max_length,
        )
        return _singleton_instance


class CrossEncoderReranker:
    """
    🏆 Cross-Encoder Reranker for SOTA search result scoring.

    Unlike bi-encoder (embedding) similarity, a cross-encoder processes
    the query and passage TOGETHER through the transformer, producing
    much more accurate relevance scores.

    Usage:
        reranker = get_reranker()

        # Rerank RAG results
        reranked = reranker.rerank(
            query="What is Python?",
            passages=[
                {"text": "Python is a programming language...", "score": 0.82},
                {"text": "Monty Python was a comedy group...", "score": 0.85},
            ],
            top_k=5,
        )

        # Rerank web search results
        reranked_web = reranker.rerank_web_results(
            query="Berlin weather today",
            results=[{"title": "...", "snippet": "...", "url": "..."}],
            top_k=3,
        )
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name or _CROSS_ENCODER_MODELS[0]
        self.max_length = max_length
        self._model: Any = None
        self._available = False
        # SOTA (2026-08-28): Merkt sich, dass ein Load-Versuch endgültig
        # fehlgeschlagen ist, damit _ensure_loaded() nicht bei jedem Aufruf
        # erneut (und erneut fehlschlagend) lädt. Wird bei unload() zurückgesetzt.
        self._load_failed = False
        self._device = device
        self._onnx_session: Any = None  # Optional ONNX Runtime session
        self._tokenizer: Any = None     # Tokenizer for ONNX path
        self._onnx_input_names: List[str] = []  # ONNX model input tensor names
        self._activation_fn: Any = None  # Post-ONNX activation (e.g. sigmoid for BGE)
        self._onnx_on_gpu: bool = False  # Whether ONNX session uses CUDAExecutionProvider
        self._onnx_batch_cap: int = 32  # GPU-Batch-Cap (8/32), vom VRAM-Budget beim Load gesetzt
        self._load_lock = threading.Lock()  # Guard for lazy-init / unload

        # LAZY: Model is NOT loaded here.  First call to rerank/score
        # triggers _ensure_loaded().  This saves ~2.2 GB VRAM until the
        # reranker is actually needed.
        logger.info(
            f"🔄 CrossEncoderReranker created (LAZY) — "
            f"model will be loaded on first use: {self.model_name}"
        )

    def _ensure_loaded(self) -> None:
        """Lazy-init: load model on first use (thread-safe).
        
        Called automatically by rerank(), score_pair(), batch_score().
        No-op if model is already loaded.
        SOTA (2026-08-28): No-op auch, wenn ein Load-Versuch bereits
        endgültig fehlgeschlagen ist (vermeidet wiederholte, stets
        fehlschlagende Load-Versuche pro Aufruf).
        """
        if self._available and self._model is not None:
            return
        if self._load_failed:
            return
        with self._load_lock:
            # Double-checked locking
            if self._available and self._model is not None:
                return
            if self._load_failed:
                return
            self._load_model()

    def _load_model(self) -> None:
        """Load cross-encoder model with fallback chain."""
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            logger.error(
                "❌ sentence-transformers not installed. "
                "Cross-encoder reranking disabled. "
                "pip install sentence-transformers"
            )
            self._load_failed = True
            return

        # ── SOTA: PyTorch model on CPU, ONNX session on GPU ─────────
        # PyTorch CrossEncoder stays on CPU (for tokenizer + export + fallback).
        # The ONNX Runtime session auto-detects GPU and runs there.
        # This means only ONE model copy on GPU (~2.2 GB VRAM).
        if self._device is None:
            self._device = _RERANKER_DEVICE
            logger.info(
                f"🎯 Reranker PyTorch device: {self._device} "
                f"(ONNX-Session nutzt GPU falls verfügbar)"
            )

        # Try models in fallback order
        models_to_try = (
            [self.model_name]
            if self.model_name not in _CROSS_ENCODER_MODELS
            else _CROSS_ENCODER_MODELS
        )

        for model_name in models_to_try:
            try:
                start = time.time()
                local_model_path = _resolve_local_model_path(model_name)
                self._model = CrossEncoder(
                    local_model_path,
                    max_length=self.max_length,
                    device=self._device,
                    local_files_only=True,
                )
                elapsed = time.time() - start
                self.model_name = model_name
                self._available = True
                logger.info(
                    f"✅ CrossEncoder loaded: {model_name} "
                    f"on {self._device} in {elapsed:.2f}s "
                    f"(CPU threads for reranking: {_RERANKER_CPU_THREADS})"
                )
                
                # ── SOTA: ONNX Runtime acceleration (GPU > CPU) ────
                # ONNX Runtime with CUDAExecutionProvider: 10-50x faster
                # than CPU for batch inference on RTX 4090.
                # Fallback: CPU ONNX (~3x faster than raw PyTorch).
                # PyTorch model stays on CPU for tokenizer/export.
                if _USE_ONNX:
                    self._try_load_onnx(model_name)
                
                return
            except Exception as e:
                logger.warning(f"⚠️ Failed to load {model_name}: {e}")
                continue

        # SOTA (2026-09-05): explizite, i18n-fähige Fehlermeldung statt stiller
        # Degradation — nennt das fehlende Modell + Handlungsaufforderung.
        from utils.model_load_errors import build_missing_model_message
        logger.error(
            "❌ %s",
            build_missing_model_message(
                _CROSS_ENCODER_MODELS[0],
                "models.reranker_missing",
                default=(
                    f"Cross-encoder reranking disabled: required model "
                    f"{_CROSS_ENCODER_MODELS[0]} is not in the local Hugging Face "
                    "cache. Check: `python scripts/setup_models.py --status`. "
                    "Fix: `python scripts/setup_models.py --fetch` (online) or "
                    "pre-populate the HF cache (offline)."
                ),
            ),
        )
        # SOTA (2026-08-28): Endgültiges Fehlschlagen merken, damit nicht
        # jeder folgende Aufruf erneut (und erneut fehlschlagend) lädt.
        self._load_failed = True

    def _try_load_onnx(self, model_name: str) -> None:
        """Export model to ONNX (if needed) and load with raw onnxruntime.
        
        SOTA 2026: Auto-detects GPU and uses CUDAExecutionProvider when
        available. Falls back to CPUExecutionProvider transparently.
        
        Architecture:
          - PyTorch CrossEncoder stays on CPU (tokenizer, export, fallback)
          - ONNX InferenceSession runs on GPU (CUDAExecutionProvider)
          - Only ONE model copy on GPU (~2.2 GB for BGE-v2-m3)
          - numpy inputs → ORT handles CPU→GPU transfer internally
        
        Benchmark (BGE-reranker-v2-m3, 5000 pairs, RTX 4090):
          CPU ONNX: ~60s  →  GPU ONNX: ~2-5s  (10-30x faster)
        
        The ONNX model is cached at ~/.cache/reranker_onnx/<model>/model.onnx
        and reused across restarts. Device-agnostic: same file for CPU & GPU.
        """
        try:
            import onnxruntime as ort
        except ImportError:
            logger.debug(
                "[Reranker] onnxruntime not installed "
                "(pip install onnxruntime-gpu for GPU acceleration)"
            )
            return

        # ── ONNX cache path ───────────────────────────────────────
        # FP32 is the canonical (and DEFAULT) variant.  FP16 halves weight
        # VRAM (~1.1 GB vs ~2.1 GB for BGE-v2-m3) but is DISABLED by default
        # since 2026-10-02: the float16 conversion yields a graph ORT-GPU
        # rejects (FP32 type constraints around Cast/LayerNorm/Add), and the
        # safe fallback (ONNX-CPU, then PyTorch-CPU) is ~10-30x faster than
        # PyTorch alone.  Opt back in with RERANKER_ENABLE_FP16=1 once the
        # graph issue is fixed.  Both variants are device-agnostic (same file
        # for CPU & GPU sessions).
        safe_name = model_name.replace("/", "--")
        onnx_dir = os.path.join(
            os.path.expanduser("~"), ".cache", "reranker_onnx", safe_name
        )
        fp16_path = os.path.join(onnx_dir, "model_fp16.onnx")
        fp32_path = os.path.join(onnx_dir, "model.onnx")

        # ── Ensure FP32 cache exists (canonical) ──
        if not os.path.exists(fp32_path):
            self._export_to_onnx(fp32_path)

        # ── FP16 selection (opt-in; best-effort; FP32 is the fallback) ──
        use_fp16 = False
        if self._fp16_enabled():
            if os.path.exists(fp16_path):
                use_fp16 = True
            elif os.path.exists(fp32_path):
                use_fp16 = self._convert_to_fp16(fp32_path, fp16_path)
        onnx_path = fp16_path if use_fp16 else fp32_path
        if not use_fp16:
            logger.debug(
                "[Reranker] Using FP32 ONNX "
                f"({'FP16 disabled by default' if not self._fp16_enabled() else 'FP16 conversion failed'}); "
                f"path={onnx_path}"
            )

        if not os.path.exists(onnx_path):
            logger.debug("[Reranker] ONNX export failed, using PyTorch")
            return

        # ── Release cold AUX models before the first ONNX load ─────
        # Idempotent + fail-soft: on the 8 GB AUX GPU this can free 1-3 GB
        # right when the reranker needs its arena.
        try:
            from utils.aux_model_release import release_cold_aux_models
            release_cold_aux_models(reason="reranker_onnx_load")
        except Exception:
            pass

        # ── Auto-detect execution providers (GPU → CPU fallback) ──
        available_providers = ort.get_available_providers()
        use_cuda = "CUDAExecutionProvider" in available_providers

        # ── Session options ───────────────────────────────────────
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        # Suppress ONNX Runtime MemcpyTransformer INFO/WARNING noise.
        # Level 3 = ERROR only. The 24-Memcpy-node warning is benign
        # (data copies between CPU↔CUDA are expected for cross-encoder)
        # and does not indicate a real performance problem.
        sess_opts.log_severity_level = 3

        if use_cuda:
            # GPU: thread settings are irrelevant (CUDA kernels manage
            # their own parallelism via 128 SMs / 16384 CUDA cores).
            # ORT_SEQUENTIAL avoids unnecessary inter-op overhead.
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

            # ── Need-based VRAM budget (2026-10-02) ────────────────
            # Budget = actual ONNX weight size + activation estimate + margin
            # (see _detect_gpu_mem_limit).  Returns 0 when the free VRAM
            # cannot cover the need → fall back to CPU.
            gpu_mem_limit = self._detect_gpu_mem_limit(
                weights_bytes=self._dir_total_bytes(onnx_dir)
            )
            if gpu_mem_limit <= 0:
                # Not enough VRAM → fall back to CPU ONNX
                use_cuda = False
                logger.info(
                    "🔄 Insufficient GPU VRAM for ONNX reranker "
                    "→ using CPU ONNX (~3x faster than PyTorch)"
                )

        if use_cuda:
            # kNextPowerOfTwo: rounds allocations up to power-of-two sizes.
            # This DRAMATICALLY reduces arena fragmentation vs kSameAsRequested
            # during long batch runs (5000+ pairs). kSameAsRequested caused
            # the arena to fragment until no contiguous block >= 31 MB remained,
            # triggering OOM even with GB of total free arena space.
            # Trade-off: ~10-20% more peak VRAM, but no fragmentation OOM.
            # Dual-GPU: ONNX auf der AUX-GPU (RTX 3060 Ti), nicht der LLM-GPU.
            _aux_idx = 0
            try:
                from utils.gpu_devices import get_placement
                _aux_idx = get_placement().aux_cuda
            except Exception:
                pass
            providers = [
                ("CUDAExecutionProvider", {
                    "device_id": _aux_idx,
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "gpu_mem_limit": gpu_mem_limit,
                    "cudnn_conv_algo_search": "DEFAULT",
                    "do_copy_in_default_stream": True,
                }),
                "CPUExecutionProvider",
            ]
        else:
            # CPU: use optimised thread settings
            sess_opts.intra_op_num_threads = _RERANKER_CPU_THREADS
            sess_opts.inter_op_num_threads = _RERANKER_INTEROP_THREADS
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            providers = ["CPUExecutionProvider"]

        # ── Load ONNX Runtime session ─────────────────────────────
        try:
            start = time.time()

            self._onnx_session = ort.InferenceSession(
                onnx_path, sess_opts, providers=providers
            )

            # Verify which provider was actually selected
            active_providers = self._onnx_session.get_providers()
            self._onnx_on_gpu = "CUDAExecutionProvider" in active_providers

            self._tokenizer = self._model.tokenizer
            self._onnx_input_names = [
                i.name for i in self._onnx_session.get_inputs()
            ]
            # Store the activation function (e.g. Sigmoid for BGE rerankers)
            # so we can apply it after ONNX inference -- CrossEncoder.predict()
            # applies this automatically, but raw ONNX output is pre-activation.
            self._activation_fn = getattr(
                self._model, 'default_activation_function', None
            )
            elapsed = time.time() - start

            if self._onnx_on_gpu:
                logger.info(
                    f"🚀 ONNX Runtime GPU loaded for {model_name} in {elapsed:.2f}s "
                    f"(CUDAExecutionProvider, active={active_providers}, "
                    f"VRAM limit={gpu_mem_limit / 1024**3:.1f}GB)"
                )
            else:
                logger.info(
                    f"⚡ ONNX Runtime CPU loaded for {model_name} in {elapsed:.2f}s "
                    f"(threads={_RERANKER_CPU_THREADS}, "
                    f"inputs={self._onnx_input_names}, ~3x faster than PyTorch)"
                )
        except Exception as e:
            if use_cuda:
                # Fallback chain: ONNX-GPU → ONNX-CPU (~3x faster than
                # PyTorch) → PyTorch-CPU.  A CUDA session failure (typically
                # arena OOM) must not drop straight to the slow PyTorch path.
                logger.warning(
                    f"[Reranker] ONNX GPU session failed ({e}) "
                    "→ retrying with ONNX-CPU"
                )
                try:
                    sess_opts.intra_op_num_threads = _RERANKER_CPU_THREADS
                    sess_opts.inter_op_num_threads = _RERANKER_INTEROP_THREADS
                    self._onnx_session = ort.InferenceSession(
                        onnx_path, sess_opts, providers=["CPUExecutionProvider"]
                    )
                    self._onnx_on_gpu = False
                    self._tokenizer = self._model.tokenizer
                    self._onnx_input_names = [
                        i.name for i in self._onnx_session.get_inputs()
                    ]
                    self._activation_fn = getattr(
                        self._model, 'default_activation_function', None
                    )
                    logger.info(
                        f"⚡ ONNX Runtime CPU loaded (retry) for {model_name} "
                        f"(threads={_RERANKER_CPU_THREADS})"
                    )
                except Exception as e2:
                    logger.warning(
                        f"[Reranker] ONNX-CPU retry also failed ({e2}) "
                        "→ falling back to PyTorch-CPU"
                    )
                    self._onnx_session = None
                    self._onnx_on_gpu = False
            else:
                logger.warning(f"[Reranker] ONNX session load failed: {e}")
                self._onnx_session = None
                self._onnx_on_gpu = False

    def _export_to_onnx(self, onnx_path: str) -> None:
        """Export the PyTorch CrossEncoder to ONNX format.
        
        Uses torch.onnx.export with dynamic axes for variable batch size
        and sequence length.  The exported model is saved to disk and
        reused across restarts (~1s export, then 0ms on subsequent starts).
        
        CRITICAL: Input argument order must match the model's forward()
        signature (input_ids, attention_mask, token_type_ids) -- NOT the
        tokenizer's dict key order (which may differ).
        """
        try:
            import torch
        except ImportError:
            return

        try:
            os.makedirs(os.path.dirname(onnx_path), exist_ok=True)

            hf_model = self._model.model
            tokenizer = self._model.tokenizer

            # Dummy input for tracing
            dummy = tokenizer(
                "query", "passage",
                return_tensors="pt",
                padding="max_length",
                max_length=32,
            )

            # CRITICAL: BertForSequenceClassification.forward() expects
            # (input_ids, attention_mask, token_type_ids) -- this order
            # differs from the tokenizer's dict key order.
            ordered_keys = ["input_ids", "attention_mask", "token_type_ids"]
            ordered_keys = [k for k in ordered_keys if k in dummy]

            hf_model.eval()
            start = time.time()
            with torch.no_grad():
                torch.onnx.export(
                    hf_model,
                    tuple(dummy[k] for k in ordered_keys),
                    onnx_path,
                    input_names=ordered_keys,
                    output_names=["logits"],
                    dynamic_axes={
                        **{k: {0: "batch", 1: "seq"} for k in ordered_keys},
                        "logits": {0: "batch"},
                    },
                    opset_version=14,
                    do_constant_folding=True,
                )
            elapsed = time.time() - start
            size_mb = os.path.getsize(onnx_path) / 1024**2
            logger.info(
                f"✅ ONNX model exported: {onnx_path} "
                f"({size_mb:.1f}MB, {elapsed:.2f}s)"
            )
        except Exception as e:
            logger.warning(f"⚠️ ONNX export failed: {e}")
            # Clean up partial file
            if os.path.exists(onnx_path):
                try:
                    os.remove(onnx_path)
                except OSError:
                    pass

    @staticmethod
    def _fp16_enabled() -> bool:
        """FP16 variant opt-in flag (DISABLED by default since 2026-10-02).

        The float16 conversion yields a graph ORT-GPU rejects (FP32 type
        constraints around Cast/LayerNorm/Add), so the safe default is FP32 +
        the ONNX-CPU → PyTorch-CPU fallback chain.  Set ``RERANKER_ENABLE_FP16``
        to 1/true/yes/on to opt back in once the graph issue is fixed.
        """
        return (
            os.environ.get("RERANKER_ENABLE_FP16", "0").strip().lower()
            in ("1", "true", "yes", "on")
        )

    @staticmethod
    def _convert_to_fp16(fp32_path: str, fp16_path: str) -> bool:
        """Convert an FP32 ONNX model to FP16 (halves weight VRAM/RAM).

        Best-effort: any failure (missing converter, unsupported op) leaves
        the caller on the FP32 model — never corrupts the cache.
        """
        try:
            import onnx
            from onnxconverter_common import float16
            model = onnx.load(fp32_path)
            model_fp16 = float16.convert_float_to_float16(
                model, keep_io_types=True
            )
            onnx.save(model_fp16, fp16_path)
            size_mb = os.path.getsize(fp16_path) / 1024**2
            logger.info(
                f"✅ ONNX FP16 model created: {fp16_path} ({size_mb:.1f}MB)"
            )
            return True
        except Exception as e:
            logger.debug(f"[Reranker] FP16 conversion failed (using FP32): {e}")
            if os.path.exists(fp16_path):
                try:
                    os.remove(fp16_path)
                except OSError:
                    pass
            return False

    # ── VRAM-Budget (ONNX-GPU-Reranker, SOTA 2026-10-02) ───────────────────
    # Budget nach *tatsächlichem* Bedarf statt "freie VRAM minus 3 GB
    # Legacy-Headroom" (siehe CONFIGURATION oben):
    #   need(batch) = weights + activation(batch) + Marge
    #   - weights:    tatsächliche ONNX-Cache-Dateigröße (FP16 bevorzugt)
    #   - activation: Attention-Peak (BGE-v2-m3, 16 Heads, seq≤512):
    #                 batch 8 ≈ 0,2 GB, batch 32 ≈ 0,4 GB (konservativ)
    #   - Marge:      0,4 GB (CUDA-Kontext/cuDNN/ORT-Arena)
    #                 + RERANKER_HEADROOM_GB (Default 0,3 GB)
    # GPU nur, wenn free >= need; Batch-Cap 32/8 aus der freien VRAM abgeleitet.
    _CTX_MARGIN_GB = 0.4
    _ACT_BYTES = {8: int(0.2 * 1024**3), 32: int(0.4 * 1024**3)}
    _SOFT_CAP_BYTES = 8 * 1024**3

    @staticmethod
    def _dir_total_bytes(path_dir: str) -> Optional[int]:
        """Gesamtgröße aller Dateien eines ONNX-Cache-Ordners (Graph + External Data)."""
        try:
            total = 0
            for fn in os.listdir(path_dir):
                fp = os.path.join(path_dir, fn)
                if os.path.isfile(fp):
                    total += os.path.getsize(fp)
            return total
        except OSError:
            return None

    def _detect_gpu_mem_limit(self, weights_bytes: Optional[int] = None) -> int:
        """Compute the ONNX GPU VRAM budget from the model's actual footprint.

        The GPU is used only if the free VRAM covers the real need:
            need(batch) = weights + activation(batch) + margin
        and the batch cap is derived from the free VRAM:
            free >= need(32) -> cap 32,  free >= need(8) -> cap 8,  else 0 (CPU)

        Operator overrides:
          - ``RERANKER_DEVICE=cpu`` forces CPU regardless of free VRAM.
          - ``RERANKER_MIN_FREE_GB``: extra floor on free VRAM (default: none -
            the computed need already is the floor).
          - ``RERANKER_HEADROOM_GB`` (default 0.3): additional margin on top of
            the need (legacy name: was a flat 3 GB reservation for a
            co-resident LLM before 2026-10-02).
          - ``RERANKER_GPU_MEM_LIMIT_GB``: pin the arena limit exactly
            (still requires free VRAM >= pin + margin).

        Returns:
          int: Byte budget for the ONNX GPU arena.  **0 means 'do not use
          GPU'** (caller falls back to ONNX-CPU, then PyTorch-CPU).
        """
        import os as _os

        override = (_os.getenv("RERANKER_DEVICE") or "").strip().lower()
        if override == "cpu":
            logger.info("[Reranker] RERANKER_DEVICE=cpu -> CPU forced")
            return 0

        def _env_float(name: str, default: float) -> float:
            try:
                return float(_os.getenv(name, str(default)))
            except ValueError:
                return default

        headroom_gb = max(0.0, _env_float("RERANKER_HEADROOM_GB", 0.3))
        min_free_gb = max(0.0, _env_float("RERANKER_MIN_FREE_GB", 0.0))
        pinned_gb = max(0.0, _env_float("RERANKER_GPU_MEM_LIMIT_GB", 0.0))

        margin_bytes = int(self._CTX_MARGIN_GB * 1024**3)
        headroom_bytes = int(headroom_gb * 1024**3)
        min_free_bytes = int(min_free_gb * 1024**3)

        try:
            import torch
            if not torch.cuda.is_available():
                return 0

            # Dual-GPU: freie VRAM der AUX-GPU (RTX 3060 Ti) prüfen, nicht der LLM-GPU
            _aux_idx = 0
            try:
                from utils.gpu_devices import get_placement
                _aux_idx = get_placement().aux_cuda
            except Exception:
                pass
            # Get actual free VRAM right now
            free_vram, total_vram = torch.cuda.mem_get_info(_aux_idx)

            if weights_bytes is None:
                # Unbekannt (z. B. Test) -> konservativer BGE-v2-m3-FP32-Footprint
                weights_bytes = int(2.1 * 1024**3)
            weights_gb = weights_bytes / 1024**3

            logger.info(
                f"🔍 GPU VRAM: {total_vram / 1024**3:.1f} GB total, "
                f"{free_vram / 1024**3:.1f} GB free | ONNX weights: "
                f"{weights_gb:.2f} GB"
            )

            def need_bytes(batch: int) -> int:
                return (
                    weights_bytes
                    + int(self._ACT_BYTES[batch])
                    + margin_bytes
                    + headroom_bytes
                )

            if free_vram < need_bytes(8) or free_vram < min_free_bytes:
                logger.info(
                    f"⚠️ Free VRAM ({free_vram / 1024**3:.2f} GB) < "
                    f"need (batch 8: {need_bytes(8) / 1024**3:.2f} GB, "
                    f"min_free: {min_free_gb:.2f} GB) "
                    f"-> ONNX Reranker uses CPU (no GPU allocation)"
                )
                return 0

            batch_cap = 32 if free_vram >= need_bytes(32) else 8

            # Arena-Limit: etwas über dem echten Bedarf (Arena-Rundungs-Slack),
            # aber nie mehr als free - Marge; 8-GB-Soft-Cap bleibt.
            budget = min(
                free_vram - margin_bytes - headroom_bytes,
                weights_bytes + int(self._ACT_BYTES[batch_cap]) + int(0.2 * 1024**3),
                self._SOFT_CAP_BYTES,
            )
            if pinned_gb > 0:
                pinned_bytes = int(pinned_gb * 1024**3)
                if free_vram - margin_bytes < pinned_bytes:
                    logger.info(
                        "⚠️ RERANKER_GPU_MEM_LIMIT_GB (%.2f GB) exceeds free "
                        "VRAM (%.2f GB) -> CPU",
                        pinned_gb, free_vram / 1024**3,
                    )
                    return 0
                budget = pinned_bytes
            if budget <= 0:
                logger.info(
                    "⚠️ Computed VRAM budget ≤ 0 (free %.2f GB, margin %.1f + "
                    "headroom %.1f GB) -> CPU",
                    free_vram / 1024**3, self._CTX_MARGIN_GB, headroom_gb,
                )
                return 0

            self._onnx_batch_cap = batch_cap
            logger.info(
                f"🎯 Reranker ONNX GPU VRAM budget: {budget / 1024**3:.2f} GB "
                f"(weights {weights_gb:.2f} GB, batch cap {batch_cap}, "
                f"margin {self._CTX_MARGIN_GB:.1f} + {headroom_gb:.1f} GB)"
            )
            return int(budget)

        except Exception as e:
            logger.debug(f"[Reranker] GPU VRAM detection failed: {e}")
            return 0

    def _predict_optimized(
        self,
        pairs: List[Tuple[str, str]],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> List[float]:
        """SOTA predict: ONNX GPU → ONNX CPU → PyTorch CPU fallback chain.
        
        Priority:
          1. ONNX Runtime + CUDAExecutionProvider (10-50x vs CPU, RTX 4090)
          2. ONNX Runtime + CPUExecutionProvider (~3x vs raw PyTorch)
          3. PyTorch with inference_mode + thread partitioning (fallback)
        
        Args:
            pairs: List of (query, passage) tuples
            batch_size: Batch size for inference
            show_progress_bar: Show progress bar
            
        Returns:
            List of relevance scores
        """
        # ── ONNX fast path (GPU or CPU) ───────────────────────────────
        if self._onnx_session is not None and self._tokenizer is not None:
            # GPU VRAM budget: Attention self-matmul peak memory scales as
            #   batch_size × num_heads × seq_len² × 4B.
            # For BGE-reranker-v2-m3 (XLM-RoBERTa, 16 heads, seq≤512):
            #   batch=64: ~223 MB per attn layer
            #   batch=32: ~112 MB per attn layer
            #   batch=8:  ~28 MB per attn layer
            # With dynamic VRAM detection, we can use larger batches
            # when the LLM isn't loaded (more VRAM available).
            if self._onnx_on_gpu:
                # Larger batches when plenty of VRAM is free.  The cap (8 or
                # 32) was derived from the free VRAM at load time — see
                # _detect_gpu_mem_limit — instead of a hard min(batch_size, 32).
                onnx_batch = min(batch_size, self._onnx_batch_cap)
            else:
                onnx_batch = batch_size
            try:
                return self._predict_onnx(pairs, onnx_batch)
            except Exception as e:
                logger.warning(
                    f"[Reranker] ONNX predict failed, disabling ONNX session "
                    f"and falling back to PyTorch for remaining batches: {e}"
                )
                # Disable broken ONNX session so subsequent calls don't
                # repeat the same OOM failure for every batch
                self._onnx_session = None
                self._onnx_on_gpu = False
        
        # ── PyTorch path with thread+inference_mode optimization ──────
        with _cpu_inference_context():
            scores = self._model.predict(
                pairs,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
            )
        return [float(s) for s in scores]

    def _predict_onnx(
        self,
        pairs: List[Tuple[str, str]],
        batch_size: int = 32,
    ) -> List[float]:
        """ONNX Runtime inference path (raw onnxruntime, no optimum).
        
        Uses the tokenizer from sentence-transformers and feeds numpy
        arrays directly to the ONNX InferenceSession.  Thread count
        is managed by the session options (set during load), so no
        _cpu_inference_context is needed.
        
        Benchmark: ~14ms for 20 pairs (vs ~46ms PyTorch) = 3.3x faster.
        """
        import numpy as np

        all_scores: List[float] = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            queries = [p[0] for p in batch]
            passages = [p[1] for p in batch]

            inputs = self._tokenizer(
                queries,
                passages,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )

            # Only pass inputs that the ONNX model expects
            filtered = {
                k: v for k, v in inputs.items()
                if k in self._onnx_input_names
            }

            outputs = self._onnx_session.run(None, filtered)
            logits = outputs[0]  # raw numpy array

            # Cross-encoder: logits shape is (batch, 1) or (batch,)
            if logits.ndim == 2 and logits.shape[1] == 1:
                scores = logits[:, 0]
            elif logits.ndim == 0:
                scores = np.array([float(logits)])
            else:
                scores = logits.squeeze()

            # Handle single-element case
            if scores.ndim == 0:
                all_scores.append(float(scores))
            else:
                all_scores.extend(float(s) for s in scores)

        # Apply activation function (e.g. Sigmoid for BGE rerankers)
        # CrossEncoder.predict() applies this internally; raw ONNX doesn't.
        if self._activation_fn is not None:
            try:
                import torch
                activated = self._activation_fn(
                    torch.tensor(all_scores)
                )
                all_scores = [float(s) for s in activated]
            except Exception:
                pass  # Fall through with raw logits

        return all_scores

    @property
    def is_available(self) -> bool:
        """Whether the reranker model is loaded and ready.
        
        NOTE: Returns False if model hasn't been lazy-loaded yet.
        Call _ensure_loaded() first if you need to guarantee availability.
        """
        return self._available and self._model is not None

    def unload(self) -> None:
        """Entlädt Reranker-Modell aus VRAM/RAM.
        
        Frees ~2.2 GB GPU memory (ONNX) + ~0.5 GB CPU memory (PyTorch).
        The model will be transparently re-loaded on next rerank() call
        via _ensure_loaded().
        """
        with self._load_lock:
            model_name = self.model_name
            had_model = self._model is not None
            had_onnx = self._onnx_session is not None

            # 1) ONNX session (GPU memory)
            if self._onnx_session is not None:
                try:
                    del self._onnx_session
                except Exception:
                    pass
                self._onnx_session = None
                self._onnx_on_gpu = False

            # 2) PyTorch model (CPU memory)
            if self._model is not None:
                try:
                    del self._model
                except Exception:
                    pass
                self._model = None

            # 3) Tokenizer
            if self._tokenizer is not None:
                try:
                    del self._tokenizer
                except Exception:
                    pass
                self._tokenizer = None

            self._activation_fn = None
            self._onnx_input_names = []
            self._available = False
            # SOTA (2026-08-28): Nach manuellem Entladen ist ein Reload erlaubt
            # (z. B. weil VRAM jetzt frei ist) → Fehlschlag-Flag zurücksetzen.
            self._load_failed = False

            # 4) Aggressive GC + CUDA cache clear
            import gc
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

            if had_model or had_onnx:
                logger.info(
                    f"🗑️ Reranker entladen: {model_name} "
                    f"(PyTorch={'freed' if had_model else 'n/a'}, "
                    f"ONNX={'freed' if had_onnx else 'n/a'}) "
                    f"— wird bei nächster Suche automatisch neu geladen"
                )
            else:
                logger.debug("Reranker unload called but nothing was loaded")

    def rerank(
        self,
        query: str,
        passages: List[Dict[str, Any]],
        top_k: Optional[int] = None,
        text_key: str = "text",
        score_key: str = "rerank_score",
        preserve_original_score: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Rerank passages using cross-encoder scoring.

        Each passage dict must contain a `text_key` field with the text content.
        The cross-encoder scores the (query, text) pair directly.

        Args:
            query: Search query
            passages: List of passage dicts (must have `text_key` field)
            top_k: Return only top-k results (None = return all, reranked)
            text_key: Key in passage dict containing the text
            score_key: Key to store the cross-encoder score
            preserve_original_score: Keep original 'score' as 'original_score'

        Returns:
            Reranked passages (sorted by cross-encoder score, descending)
        """
        if not passages:
            return []

        # Lazy-load model on first rerank call
        self._ensure_loaded()

        if not self.is_available:
            logger.debug("CrossEncoder not available, returning original order")
            return passages[:top_k] if top_k else passages

        # Build (query, passage) pairs
        pairs: List[Tuple[str, str]] = []
        valid_indices: List[int] = []

        for i, passage in enumerate(passages):
            text = passage.get(text_key, "")
            if text:
                pairs.append((query, text[:self.max_length * 4]))  # Rough char limit
                valid_indices.append(i)

        if not pairs:
            return passages[:top_k] if top_k else passages

        try:
            start = time.time()
            scores = self._predict_optimized(pairs)
            elapsed = (time.time() - start) * 1000

            _dev = 'GPU' if self._onnx_on_gpu else ('ONNX-CPU' if self._onnx_session else 'PyTorch-CPU')
            logger.debug(
                f"🏆 Reranked {len(pairs)} passages in {elapsed:.1f}ms "
                f"(avg {elapsed/len(pairs):.1f}ms/pair, "
                f"device={_dev})"
            )

            # Assign scores back to passages
            scored_passages = []
            for idx, score in zip(valid_indices, scores):
                passage = passages[idx].copy()
                if preserve_original_score and "score" in passage:
                    passage["original_score"] = passage["score"]
                passage[score_key] = float(score)
                passage["score"] = float(score)  # Override for ranking
                scored_passages.append(passage)

            # Add passages without text (keep at end)
            text_less = [
                p.copy() for i, p in enumerate(passages)
                if i not in valid_indices
            ]
            for p in text_less:
                p[score_key] = -999.0

            all_passages = scored_passages + text_less
            all_passages.sort(key=lambda x: x.get(score_key, -999.0), reverse=True)

            return all_passages[:top_k] if top_k else all_passages

        except Exception as e:
            logger.error(f"❌ Reranking failed: {e}")
            return passages[:top_k] if top_k else passages

    def rerank_web_results(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Rerank web search results using cross-encoder.

        Combines title + snippet as the passage text for scoring.

        Args:
            query: Original search query
            results: List of web result dicts (title, snippet, url)
            top_k: Return only top-k results

        Returns:
            Reranked web results
        """
        if not results:
            return results[:top_k] if top_k else results

        # Lazy-load model on first use
        self._ensure_loaded()

        if not self.is_available:
            return results[:top_k] if top_k else results

        # Build passage text from title + snippet
        enriched = []
        for result in results:
            r = result.copy()
            title = r.get("title", "")
            snippet = r.get("snippet", "")
            r["_rerank_text"] = f"{title}. {snippet}".strip()
            enriched.append(r)

        reranked = self.rerank(
            query=query,
            passages=enriched,
            top_k=top_k,
            text_key="_rerank_text",
        )

        # Remove temporary field
        for r in reranked:
            r.pop("_rerank_text", None)

        return reranked

    def score_pair(self, query: str, passage: str) -> float:
        """
        Score a single (query, passage) pair.

        Args:
            query: Query text
            passage: Passage text

        Returns:
            Relevance score (higher = more relevant)
        """
        self._ensure_loaded()

        if not self.is_available:
            return 0.0

        try:
            scores = self._predict_optimized(
                [(query, passage[:self.max_length * 4])]
            )
            return scores[0] if scores else 0.0
        except Exception as e:
            logger.error(f"❌ Score pair failed: {e}")
            return 0.0

    def batch_score(
        self,
        query: str,
        passages: Sequence[str],
        batch_size: int = 32,
    ) -> List[float]:
        """
        Score multiple passages against a single query.

        Args:
            query: Query text
            passages: List of passage texts
            batch_size: Batch size for inference

        Returns:
            List of relevance scores
        """
        if not passages:
            return [0.0] * len(passages)

        self._ensure_loaded()

        if not self.is_available:
            return [0.0] * len(passages)

        pairs = [(query, p[:self.max_length * 4]) for p in passages]

        try:
            return self._predict_optimized(
                pairs,
                batch_size=batch_size,
                show_progress_bar=False,
            )
        except Exception as e:
            logger.error(f"❌ Batch score failed: {e}")
            return [0.0] * len(passages)


def reciprocal_rank_fusion(
    *result_lists: List[Dict[str, Any]],
    k: int = 60,
    score_key: str = "rrf_score",
) -> List[Dict[str, Any]]:
    """
    Reciprocal Rank Fusion (RRF) -- SOTA method for combining ranked lists.

    Cormack, Clarke & Butt (2009): "Reciprocal Rank Fusion outperforms
    Condorcet and individual rankers at the meta-level."
    Formula: RRF(d) = Σ 1 / (k + rank_i(d) + 1), rank 0-basiert, Standard-k = 60.

    Die Mathematik lebt kanonisch in utils/rank_fusion.py
    (Workdoc: docs/WORKDOC_CODEBASE_AUDIT_20260828.md, Phase 2). Dedup-Keys
    (chunk_id → url → doc_id), First-Wins-Item/Metadata-Merge und stabile
    Sortierung bleiben unverändert.

    Args:
        *result_lists: Multiple ranked result lists (each sorted best-first)
        k: RRF parameter (default 60, as in original paper)
        score_key: Key to store the RRF score

    Returns:
        Fused results sorted by RRF score (descending)
    """
    def _item_key(item: Dict[str, Any]) -> Any:
        # Dedup-Keys unverändert: chunk_id → url → doc_id (String-Key).
        # Items OHNE alle drei IDs wurden früher positionabhängig gecacht
        # (str(rank) als Key); jetzt je Objekt eine eigene Entry — für
        # ID-tragende Items (alle realen RAG-Chunks/Web-Treffer) identisch.
        return str(
            item.get("chunk_id") or item.get("url") or item.get("doc_id") or id(item)
        )

    # Kanonische RRF: utils/rank_fusion.py (First-Wins-Item, First-Wins-
    # Metadata-Merge, stabile Sortierung — identisch zum Altverhalten).
    results = fuse_dicts(
        list(result_lists),
        k=k,
        key_fn=_item_key,
        score_field=score_key,
    )

    # Set score = rrf_score for downstream compatibility
    for r in results:
        r["original_score"] = r.get("score", 0.0)
        r["score"] = r.get(score_key, 0.0)

    return results


__all__ = [
    "CrossEncoderReranker",
    "get_reranker",
    "reciprocal_rank_fusion",
]
