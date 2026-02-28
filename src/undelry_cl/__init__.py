"""
tilla — Continual Learning Engine with Orthogonal Subspace Constraints

Core engine of the Tilla framework: modality-agnostic continual learning
for any PyTorch model with nn.Linear layers.
"""

__version__ = "0.1.0"

from .subspace_registry import SubspaceRegistry
from .ortho_lora_linear import OrthoLoRALinear
from .adapter_manager import AdapterManager, TaskConfig, TaskResult
from .forgetting_evaluator import ForgettingEvaluator, ForgettingMetrics

__all__ = [
    "SubspaceRegistry",
    "OrthoLoRALinear",
    "AdapterManager",
    "TaskConfig",
    "TaskResult",
    "ForgettingEvaluator",
    "ForgettingMetrics",
]
