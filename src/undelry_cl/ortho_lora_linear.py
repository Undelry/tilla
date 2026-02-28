"""
OrthoLoRALinear: Integrates orthogonal continual learning constraints with LoRA-augmented models.

This module provides a high-level wrapper that:
  1. Extracts LoRA A matrices from a PEFT-augmented model
  2. Computes orthogonal regularization loss via SubspaceRegistry
  3. Attaches gradient projection hooks via SubspaceRegistry
  4. Manages adapter lifecycle (freeze past, initialize new, register)

It does NOT depend on PEFT directly — it works with any model where LoRA
layers expose `lora_A[adapter_name].weight` tensors (which is PEFT's convention).

Usage:
    from undelry_cl import OrthoLoRALinear, SubspaceRegistry

    registry = SubspaceRegistry(constraint_mode="both")
    ortho = OrthoLoRALinear(registry)

    # Task 0: Train normally
    ortho.prepare_task(model, task_id="task_0", adapter_name="task_0")
    for batch in dataloader:
        loss = model(batch)
        orth_loss = ortho.compute_loss(model, adapter_name="task_0")
        total_loss = loss + lambda_orth * orth_loss
        total_loss.backward()
        optimizer.step()
    ortho.complete_task(model, task_id="task_0", adapter_name="task_0")

    # Task 1: With constraints
    ortho.prepare_task(model, task_id="task_1", adapter_name="task_1")
    # ... training loop with constraints active ...

Reference:
  Wang et al., "Orthogonal Subspace Learning for Language Model Continual Learning",
  Findings of EMNLP 2023.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional

from .subspace_registry import SubspaceRegistry


class OrthoLoRALinear:
    """
    Manages orthogonal constraints for LoRA-augmented PyTorch models.

    Bridges the gap between a PEFT-augmented model and SubspaceRegistry.
    Handles extraction of A matrices, hook management, and task lifecycle.

    Args:
        registry: SubspaceRegistry instance managing past subspaces.
        target_modules: Optional list of module name patterns to target.
            If None, all modules with `lora_A` attribute are targeted.
    """

    def __init__(
        self,
        registry: SubspaceRegistry,
        target_modules: Optional[list[str]] = None,
    ):
        self._registry = registry
        self._target_modules = target_modules
        self._hooks: list = []
        self._current_task_id: Optional[str] = None
        self._current_adapter: Optional[str] = None

    @property
    def registry(self) -> SubspaceRegistry:
        return self._registry

    @property
    def current_task_id(self) -> Optional[str]:
        return self._current_task_id

    # ─── LoRA A Extraction ────────────────────────────────────────

    def extract_lora_A(
        self,
        model: nn.Module,
        adapter_name: str = "default",
    ) -> dict[str, torch.Tensor]:
        """
        Extract LoRA A weight matrices from a PEFT-augmented model.

        Walks the model's named modules and collects lora_A[adapter_name].weight
        for all targeted layers.

        Args:
            model: A PyTorch model with PEFT LoRA layers injected.
            adapter_name: Name of the adapter to extract.

        Returns:
            {layer_key: A_weight} where A_weight shape is (r, d_in).
        """
        result: dict[str, torch.Tensor] = {}
        for name, module in model.named_modules():
            if not self._is_target(name, module):
                continue
            if hasattr(module, "lora_A") and adapter_name in module.lora_A:
                result[name] = module.lora_A[adapter_name].weight
        return result

    # ─── Task Lifecycle ───────────────────────────────────────────

    def prepare_task(
        self,
        model: nn.Module,
        task_id: str,
        adapter_name: str = "default",
    ) -> None:
        """
        Prepare the model for training on a new task.

        If there are past tasks registered, this method:
          - Attaches gradient projection hooks (if mode is "projection" or "both")
          - Sets self._current_task_id for loss computation

        Call this BEFORE the training loop.

        Args:
            model: The PEFT-augmented model.
            task_id: Unique ID for the new task.
            adapter_name: Name of the adapter being trained.
        """
        self._current_task_id = task_id
        self._current_adapter = adapter_name

        # Remove any existing hooks from previous tasks
        self._remove_hooks()

        # Attach projection hooks if needed
        mode = self._registry.constraint_mode
        if mode in ("projection", "both") and self._registry.num_tasks > 0:
            self._attach_projection_hooks(model, adapter_name)

    def complete_task(
        self,
        model: nn.Module,
        task_id: str,
        adapter_name: str = "default",
    ) -> None:
        """
        Mark a task as complete and register its subspace.

        This method:
          1. Extracts the trained A matrices
          2. Registers them in the SubspaceRegistry
          3. Freezes the adapter's parameters
          4. Removes gradient hooks

        Call this AFTER the training loop.

        Args:
            model: The PEFT-augmented model.
            task_id: Must match the task_id used in prepare_task().
            adapter_name: Name of the adapter that was trained.
        """
        # Extract and register A matrices
        lora_A_dict = self.extract_lora_A(model, adapter_name)

        # Detach for registration (registry clones internally)
        detached = {k: v.data for k, v in lora_A_dict.items()}
        self._registry.register_task(task_id, detached)

        # Freeze the adapter's parameters
        self._freeze_adapter(model, adapter_name)

        # Clean up hooks
        self._remove_hooks()
        self._current_task_id = None
        self._current_adapter = None

    # ─── Loss Computation ─────────────────────────────────────────

    def compute_loss(
        self,
        model: nn.Module,
        adapter_name: str = "default",
    ) -> torch.Tensor:
        """
        Compute the orthogonal regularization loss for the current task.

        Only available when constraint_mode is "regularization" or "both".
        Returns zero if no past tasks are registered.

        Args:
            model: The PEFT-augmented model (during training).
            adapter_name: Name of the adapter being trained.

        Returns:
            Scalar loss tensor (differentiable).
        """
        current_A = self.extract_lora_A(model, adapter_name)
        return self._registry.compute_orthogonal_loss(current_A)

    # ─── Internal ─────────────────────────────────────────────────

    def _is_target(self, name: str, module: nn.Module) -> bool:
        """Check if a module should be targeted for LoRA extraction."""
        if not hasattr(module, "lora_A"):
            return False
        if self._target_modules is None:
            return True
        return any(pattern in name for pattern in self._target_modules)

    def _attach_projection_hooks(
        self,
        model: nn.Module,
        adapter_name: str,
    ) -> None:
        """Attach gradient projection hooks to the current adapter's A matrices."""
        for name, module in model.named_modules():
            if not self._is_target(name, module):
                continue
            if hasattr(module, "lora_A") and adapter_name in module.lora_A:
                lora_linear = module.lora_A[adapter_name]
                hook_fn = self._registry.get_projection_hook(name)
                handle = lora_linear.weight.register_hook(hook_fn)
                self._hooks.append(handle)

    def _remove_hooks(self) -> None:
        """Remove all gradient projection hooks."""
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()

    def _freeze_adapter(self, model: nn.Module, adapter_name: str) -> None:
        """Freeze all parameters of a specific adapter."""
        for name, module in model.named_modules():
            if not self._is_target(name, module):
                continue
            for attr_name in ("lora_A", "lora_B"):
                lora_dict = getattr(module, attr_name, None)
                if lora_dict is not None and adapter_name in lora_dict:
                    for param in lora_dict[adapter_name].parameters():
                        param.requires_grad_(False)

    def __repr__(self) -> str:
        return (
            f"OrthoLoRALinear("
            f"registry={self._registry!r}, "
            f"current_task={self._current_task_id}, "
            f"hooks={len(self._hooks)})"
        )
