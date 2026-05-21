"""
VULGARIS — Foundational Industrial AI Model
============================================

A novel architecture for industrial time-series, IoT, and telecom telemetry.
Pure numpy autograd. No PyTorch. No TensorFlow.

Quick start::

    from vulgaris import Vulgaris, ModelConfig

    config = ModelConfig(input_dim=9, n_classes=5)
    model = Vulgaris(config)
    output, aux = model(x)  # x: (batch, channels, timesteps)

Pretraining::

    from vulgaris.training import TrainingPipeline, VulgarisLoss
    from vulgaris.training import SpectralAdamW, CosineSchedule

    loss_fn  = VulgarisLoss(config)
    optimizer = SpectralAdamW(model.parameters(), lr=3e-4)
    scheduler = CosineSchedule(optimizer, warmup_steps=1000,
                               max_steps=100_000, min_lr=1e-6)
    pipeline = TrainingPipeline(model, config, loss_fn, optimizer, scheduler)
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__  = "VULGARIS Contributors"
__license__ = "Apache-2.0"

# ── Public re-exports ──────────────────────────────────────────────────────

from config import ModelConfig
from config import (
    ASEConfig,
    SSSRConfig,
    CRGConfig,
    HMBConfig,
    SHCALConfig,
    DAHConfig,
    ESEConfig,
    HTDConfig,
    SafetyConfig,
    TrainingConfig,
    MultiTaskConfig,
)

from model.vulgaris import Vulgaris, VulgarisState, OutputHead

from engine.tensor import Tensor, Parameter, zeros, ones, randn, rand, cat, stack
from engine.module import Module

from training.pipeline   import TrainingPipeline
from training.loss       import VulgarisLoss
from training.optimizer  import SpectralAdamW, CosineSchedule
from training.conformal  import NonStationaryConformal

from modules.multitask_head import MultiTaskHead
from monitoring.drift       import DriftDetector

__all__ = [
    # Version
    "__version__",
    # Config
    "ModelConfig",
    "ASEConfig", "SSSRConfig", "CRGConfig", "HMBConfig",
    "SHCALConfig", "DAHConfig", "ESEConfig", "HTDConfig",
    "SafetyConfig", "TrainingConfig", "MultiTaskConfig",
    # Model
    "Vulgaris", "VulgarisState", "OutputHead",
    # Engine
    "Tensor", "Parameter", "Module",
    "zeros", "ones", "randn", "rand", "cat", "stack",
    # Training
    "TrainingPipeline", "VulgarisLoss",
    "SpectralAdamW", "CosineSchedule", "NonStationaryConformal",
    # Heads & monitoring
    "MultiTaskHead", "DriftDetector",
]
