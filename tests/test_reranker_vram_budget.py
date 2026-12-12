"""VRAM-budget, env-var, and DLL-path tests for the ONNX cross-encoder reranker.

Covers the 2026-10-02 behaviour (see AGENTS.md "Dual-GPU-Platzierung"):
  * ``_detect_gpu_mem_limit`` reads LIVE free VRAM (``torch.cuda.mem_get_info``),
    never total capacity, and returns 0 (→ ONNX-CPU → PyTorch-CPU) when the free
    budget is insufficient — the ~2.1 GB reranker must not OOM a GPU that
    LM Studio already occupies.
  * ``RERANKER_DEVICE=cpu`` / ``RERANKER_MIN_FREE_GB`` /
    ``RERANKER_GPU_MEM_LIMIT_GB`` operator overrides.
  * ``_fp16_enabled``: FP16 is opt-in (disabled by default; the FP16 graph is
    rejected by ORT-GPU due to FP32 type constraints).
  * ``_ensure_cuda_dll_search_path`` is idempotent (adds torch/lib so the ORT
    CUDA EP can find cudnn64_9.dll instead of silently falling back to CPU).

No model is loaded and no real GPU is required: ``torch.cuda.mem_get_info`` and
``is_available`` are monkeypatched with controlled (free, total) values.
"""
import pytest
import torch

import agent.reranker as reranker_module
from agent.reranker import CrossEncoderReranker

_GB = 1024**3
_WEIGHTS = int(2.1 * _GB)  # BGE-reranker-v2-m3 FP32 footprint (matches default)


@pytest.fixture(autouse=True)
def _clean_reranker_env(monkeypatch):
    for var in (
        "RERANKER_DEVICE",
        "RERANKER_MIN_FREE_GB",
        "RERANKER_GPU_MEM_LIMIT_GB",
        "RERANKER_HEADROOM_GB",
        "RERANKER_ENABLE_FP16",
    ):
        monkeypatch.delenv(var, raising=False)


def _patch_cuda(monkeypatch, free_gb: float, total_gb: float = 8.0) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda idx=0: (int(free_gb * _GB), int(total_gb * _GB)),
    )


# ── Budget logic: live free VRAM, never total capacity ──────────────────────

def test_insufficient_free_vram_falls_back_to_cpu(monkeypatch):
    # 1.0 GB free < need(batch 8) = 2.1 + 0.2 + 0.4 + 0.3 = 3.0 GB -> CPU
    _patch_cuda(monkeypatch, free_gb=1.0, total_gb=8.0)
    assert CrossEncoderReranker()._detect_gpu_mem_limit(_WEIGHTS) == 0


def test_sufficient_free_vram_uses_gpu_batch32(monkeypatch):
    # 6.0 GB free >= need(batch 32) = 3.2 GB -> GPU, batch cap 32
    _patch_cuda(monkeypatch, free_gb=6.0, total_gb=8.0)
    r = CrossEncoderReranker()
    assert r._detect_gpu_mem_limit(_WEIGHTS) > 0
    assert r._onnx_batch_cap == 32


def test_mid_free_vram_uses_gpu_batch8(monkeypatch):
    # 3.1 GB free >= need(8)=3.0 but < need(32)=3.2 -> GPU, batch cap 8
    _patch_cuda(monkeypatch, free_gb=3.1, total_gb=8.0)
    r = CrossEncoderReranker()
    assert r._detect_gpu_mem_limit(_WEIGHTS) > 0
    assert r._onnx_batch_cap == 8


# ── Operator overrides ────────────────────────────────────────────────────────

def test_reranker_device_cpu_forces_cpu(monkeypatch):
    _patch_cuda(monkeypatch, free_gb=6.0, total_gb=8.0)
    monkeypatch.setenv("RERANKER_DEVICE", "cpu")
    assert CrossEncoderReranker()._detect_gpu_mem_limit(_WEIGHTS) == 0


def test_min_free_floor_enforced(monkeypatch):
    # free=3.1 GB passes need(8)=3.0 GB, but the 4 GB floor rejects it
    _patch_cuda(monkeypatch, free_gb=3.1, total_gb=8.0)
    monkeypatch.setenv("RERANKER_MIN_FREE_GB", "4.0")
    assert CrossEncoderReranker()._detect_gpu_mem_limit(_WEIGHTS) == 0


def test_gpu_mem_limit_pin_exceeds_free_returns_cpu(monkeypatch):
    # pin 8.0 GB > (free 6.0 GB - margin 0.4 GB) -> CPU
    _patch_cuda(monkeypatch, free_gb=6.0, total_gb=8.0)
    monkeypatch.setenv("RERANKER_GPU_MEM_LIMIT_GB", "8.0")
    assert CrossEncoderReranker()._detect_gpu_mem_limit(_WEIGHTS) == 0


def test_gpu_mem_limit_pin_within_free_uses_pin(monkeypatch):
    _patch_cuda(monkeypatch, free_gb=6.0, total_gb=8.0)
    monkeypatch.setenv("RERANKER_GPU_MEM_LIMIT_GB", "2.0")
    budget = CrossEncoderReranker()._detect_gpu_mem_limit(_WEIGHTS)
    assert budget == int(2.0 * _GB)


# ── FP16 is opt-in (disabled by default) ─────────────────────────────────────

def test_fp16_disabled_by_default():
    assert CrossEncoderReranker._fp16_enabled() is False


def test_fp16_opt_in(monkeypatch):
    monkeypatch.setenv("RERANKER_ENABLE_FP16", "1")
    assert CrossEncoderReranker._fp16_enabled() is True


# ── CUDA DLL search path (idempotent) ────────────────────────────────────────

def test_ensure_cuda_dll_search_path_idempotent():
    # Must not raise when called repeatedly (the module already applied it).
    reranker_module._ensure_cuda_dll_search_path()
    reranker_module._ensure_cuda_dll_search_path()
    assert reranker_module._DLL_SEARCH_PATH_SET is True