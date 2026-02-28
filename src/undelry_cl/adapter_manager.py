"""
AdapterManager: Orchestrates sequential continual learning with O-LoRA.

Provides a high-level API that wraps the full train→register→next pipeline:
  1. Inject LoRA adapter for a new task
  2. Train with orthogonal constraints (regularization + projection)
  3. Register the learned subspace and freeze the adapter
  4. Move to the next task

Works with any PyTorch model + PEFT LoRA injection.

Usage:
    from undelry_cl import SubspaceRegistry, OrthoLoRALinear
    from undelry_cl.adapter_manager import AdapterManager

    registry = SubspaceRegistry(constraint_mode="both")
    manager = AdapterManager(registry)
    results = manager.train_sequential(model, task_configs)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Optional, Callable

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .subspace_registry import SubspaceRegistry
from .ortho_lora_linear import OrthoLoRALinear


@dataclass
class TaskConfig:
    """Configuration for a single task in sequential learning."""
    task_id: str
    train_loader: DataLoader
    val_loader: Optional[DataLoader] = None
    epochs: int = 10
    lr: float = 1e-3
    lambda_orth: float = 0.1
    lora_config_dict: Optional[dict] = None  # passed to peft.LoraConfig


@dataclass
class TaskResult:
    """Result from training a single task."""
    task_id: str
    train_losses: list[float] = field(default_factory=list)
    val_accuracies: list[float] = field(default_factory=list)
    best_val_acc: float = 0.0


class AdapterManager:
    """
    Manages sequential continual learning with O-LoRA adapters.

    Wraps SubspaceRegistry + OrthoLoRALinear to provide a single
    train_sequential() call that handles the full lifecycle.

    Args:
        registry: SubspaceRegistry instance.
        target_modules: Module name patterns for LoRA (e.g. ["q_proj", "v_proj"]).
        device: Device to train on.
    """

    def __init__(
        self,
        registry: SubspaceRegistry,
        target_modules: Optional[list[str]] = None,
        device: str = "cpu",
    ):
        self._registry = registry
        self._ortho = OrthoLoRALinear(registry, target_modules=target_modules)
        self._device = torch.device(device)
        self._target_modules = target_modules

    @property
    def registry(self) -> SubspaceRegistry:
        return self._registry

    @property
    def ortho(self) -> OrthoLoRALinear:
        return self._ortho

    def train_on_task(
        self,
        model: nn.Module,
        task_id: str,
        train_loader: DataLoader,
        epochs: int = 10,
        lr: float = 1e-3,
        lambda_orth: float = 0.1,
        lora_config_dict: Optional[dict] = None,
        val_loader: Optional[DataLoader] = None,
        callback: Optional[Callable[[int, float, float], None]] = None,
    ) -> TaskResult:
        """
        Train one task with O-LoRA constraints.

        Steps:
          1. Inject a new LoRA adapter (via PEFT inject_adapter_in_model)
          2. prepare_task() — attach projection hooks if past tasks exist
          3. Train for `epochs` with cross-entropy + lambda_orth * orth_loss
          4. complete_task() — register subspace, freeze adapter

        Args:
            model: The base model (will be modified in-place with LoRA).
            task_id: Unique identifier for this task.
            train_loader: Training data yielding (X, y) batches.
            epochs: Number of training epochs.
            lr: Learning rate.
            lambda_orth: Weight for orthogonal regularization loss.
            lora_config_dict: Dict for peft.LoraConfig. If None, uses defaults.
            val_loader: Optional validation loader for tracking accuracy.
            callback: Optional callback(epoch, train_loss, val_acc) per epoch.

        Returns:
            TaskResult with training history.
        """
        from peft import LoraConfig, inject_adapter_in_model

        # Default LoRA config
        if lora_config_dict is None:
            lora_config_dict = {
                "r": 4,
                "lora_alpha": 8,
                "lora_dropout": 0.05,
                "bias": "none",
                "target_modules": self._target_modules or ["q_proj", "v_proj"],
            }

        # 1. Inject LoRA adapter
        lora_config = LoraConfig(**lora_config_dict)
        model = inject_adapter_in_model(lora_config, model, adapter_name=task_id)
        model.to(self._device)

        # 2. Prepare task (attach hooks if past tasks exist)
        self._ortho.prepare_task(model, task_id, task_id)

        # Optimizer for trainable params only
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.Adam(trainable, lr=lr)
        criterion = nn.CrossEntropyLoss()

        result = TaskResult(task_id=task_id)

        # 3. Training loop
        model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            n_batches = 0

            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self._device)
                y_batch = y_batch.to(self._device)

                optimizer.zero_grad()
                logits = model(X_batch)
                task_loss = criterion(logits, y_batch)
                orth_loss = self._ortho.compute_loss(model, task_id)
                total_loss = task_loss + lambda_orth * orth_loss
                total_loss.backward()
                optimizer.step()

                epoch_loss += total_loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            result.train_losses.append(avg_loss)

            # Validation
            val_acc = 0.0
            if val_loader is not None:
                val_acc = self._evaluate(model, val_loader)
                result.val_accuracies.append(val_acc)
                if val_acc > result.best_val_acc:
                    result.best_val_acc = val_acc

            if callback is not None:
                callback(epoch, avg_loss, val_acc)

        # 4. Complete task
        self._ortho.complete_task(model, task_id, task_id)

        return result

    def train_sequential(
        self,
        model: nn.Module,
        task_configs: list[TaskConfig],
        callback: Optional[Callable[[str, int, float, float], None]] = None,
    ) -> list[TaskResult]:
        """
        Train on multiple tasks sequentially with O-LoRA.

        Args:
            model: Base model (modified in-place).
            task_configs: List of TaskConfig for each task in order.
            callback: Optional callback(task_id, epoch, loss, val_acc).

        Returns:
            List of TaskResult, one per task.
        """
        results = []
        for config in task_configs:
            task_callback = None
            if callback is not None:
                tid = config.task_id
                task_callback = lambda ep, loss, acc, _tid=tid: callback(_tid, ep, loss, acc)

            result = self.train_on_task(
                model=model,
                task_id=config.task_id,
                train_loader=config.train_loader,
                epochs=config.epochs,
                lr=config.lr,
                lambda_orth=config.lambda_orth,
                lora_config_dict=config.lora_config_dict,
                val_loader=config.val_loader,
                callback=task_callback,
            )
            results.append(result)

        return results

    def _evaluate(self, model: nn.Module, dataloader: DataLoader) -> float:
        """Compute accuracy on a dataloader."""
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for X_batch, y_batch in dataloader:
                X_batch = X_batch.to(self._device)
                y_batch = y_batch.to(self._device)
                logits = model(X_batch)
                preds = logits.argmax(dim=1)
                correct += (preds == y_batch).sum().item()
                total += y_batch.size(0)
        model.train()
        return correct / max(total, 1)
