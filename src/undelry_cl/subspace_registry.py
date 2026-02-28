"""
SubspaceRegistry: Manages past task subspaces and provides orthogonal constraints.

This module is the core of the Undelry continual learning engine. It stores
LoRA A matrices from past tasks and provides two types of orthogonal constraints:

  (A) Regularization loss: soft penalty on subspace overlap (O-LoRA paper, EMNLP 2023)
  (B) Gradient projection: hard constraint that removes past-subspace components from gradients

Users select the mode via `constraint_mode`: "regularization", "projection", or "both".

Key design decisions:
  - Stores A matrices in PEFT's convention: shape (r, d_in), NOT the paper's (d_in, r)
  - Does NOT depend on PEFT directly; accepts plain tensors via {layer_key: Tensor} dicts
  - Projection matrices are never materialized as (d, d); instead we store Q and compute
    v - Q @ (Q^T @ v) on the fly to save memory
  - QR decomposition uses torch.linalg.qr (Householder, numerically stable)

Reference:
  Wang et al., "Orthogonal Subspace Learning for Language Model Continual Learning",
  Findings of EMNLP 2023. https://arxiv.org/abs/2310.14152
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Callable, Literal


class SubspaceRegistry:
    """
    Manages past task subspaces and provides orthogonal constraints.

    Each LoRA-targeted layer (identified by layer_key) has its own independent
    registry of past A matrices and orthonormal bases.

    Args:
        constraint_mode: One of "regularization", "projection", or "both".
        device: Device for internal tensors. Defaults to CPU; move with .to().
    """

    VALID_MODES = ("regularization", "projection", "both")

    def __init__(
        self,
        constraint_mode: Literal["regularization", "projection", "both"] = "regularization",
        device: torch.device | str = "cpu",
    ):
        if constraint_mode not in self.VALID_MODES:
            raise ValueError(
                f"constraint_mode must be one of {self.VALID_MODES}, got '{constraint_mode}'"
            )
        self._constraint_mode = constraint_mode
        self._device = torch.device(device)

        # {task_id: {layer_key: Tensor(r, d_in)}}
        self._stored_tasks: dict[str, dict[str, torch.Tensor]] = {}
        self._task_order: list[str] = []  # insertion order

        # Orthonormal bases for projection mode. {layer_key: Tensor(d_in, r_total)}
        # Built lazily from stored A matrices via QR decomposition.
        self._orthonormal_bases: dict[str, torch.Tensor] = {}

    # ─── Properties ───────────────────────────────────────────────

    @property
    def constraint_mode(self) -> str:
        return self._constraint_mode

    @property
    def num_tasks(self) -> int:
        return len(self._task_order)

    @property
    def task_ids(self) -> list[str]:
        return list(self._task_order)

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def layer_keys(self) -> set[str]:
        """All layer keys seen across all registered tasks."""
        keys: set[str] = set()
        for task_dict in self._stored_tasks.values():
            keys.update(task_dict.keys())
        return keys

    # ─── Task Management ──────────────────────────────────────────

    def register_task(
        self,
        task_id: str,
        lora_A_dict: dict[str, torch.Tensor],
    ) -> None:
        """
        Register a completed task's LoRA A matrices.

        Call this after finishing training on a task. The A matrices are
        cloned and stored in frozen state. If projection mode is active,
        the orthonormal bases are recomputed.

        Args:
            task_id: Unique identifier for the task (e.g. "task_0", "subject_01").
            lora_A_dict: {layer_key: A_matrix} where A_matrix has shape (r, d_in)
                         following PEFT's internal convention.
        """
        if task_id in self._stored_tasks:
            raise ValueError(f"Task '{task_id}' is already registered.")

        # Clone and detach to ensure independence from the model's live parameters
        frozen: dict[str, torch.Tensor] = {}
        for layer_key, A in lora_A_dict.items():
            frozen[layer_key] = A.detach().clone().to(self._device)
        self._stored_tasks[task_id] = frozen
        self._task_order.append(task_id)

        # Recompute orthonormal bases if needed
        if self._constraint_mode in ("projection", "both"):
            for layer_key in frozen:
                self._recompute_basis(layer_key)

    # ─── Regularization Loss (Approach A) ─────────────────────────

    def compute_orthogonal_loss(
        self,
        current_lora_A_dict: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute the orthogonality regularization loss.

        L_orth = Σ_layers Σ_past_tasks ||A_i @ A_t^T||²_F

        where A_i is a past task's A matrix and A_t is the current task's A matrix,
        both in PEFT convention (r, d_in).

        Args:
            current_lora_A_dict: {layer_key: A_t} for the task currently being trained.

        Returns:
            Scalar tensor. Zero if no past tasks are registered.

        Raises:
            RuntimeError: If constraint_mode is "projection" only.
        """
        if self._constraint_mode == "projection":
            raise RuntimeError(
                "compute_orthogonal_loss() is not available in 'projection' mode. "
                "Use 'regularization' or 'both'."
            )

        if self.num_tasks == 0:
            # No past tasks → no constraint needed
            return torch.tensor(0.0, device=self._device, requires_grad=True)

        loss = torch.tensor(0.0, device=self._device)

        for layer_key, A_t in current_lora_A_dict.items():
            # A_t shape: (r_t, d_in)
            for task_id in self._task_order:
                past_dict = self._stored_tasks[task_id]
                if layer_key not in past_dict:
                    continue
                A_i = past_dict[layer_key]  # (r_i, d_in), frozen
                # O_{i,t} = A_i @ A_t^T → (r_i, r_t)
                O_it = A_i @ A_t.T
                loss = loss + torch.sum(O_it ** 2)

        return loss

    # ─── Gradient Projection (Approach B) ─────────────────────────

    def get_projection_hook(self, layer_key: str) -> Callable[[torch.Tensor], torch.Tensor]:
        """
        Return a gradient hook that projects out past-subspace components.

        The hook modifies gradients of lora_A.weight in-place:
            grad_proj = grad - (Q @ Q^T @ grad^T)^T
        where Q is the orthonormal basis spanning all past tasks' A columns.

        Args:
            layer_key: Identifier of the target layer.

        Returns:
            A function suitable for `param.register_hook(hook)`.

        Raises:
            RuntimeError: If constraint_mode is "regularization" only.
        """
        if self._constraint_mode == "regularization":
            raise RuntimeError(
                "get_projection_hook() is not available in 'regularization' mode. "
                "Use 'projection' or 'both'."
            )

        # Capture Q via closure. If Q doesn't exist yet (no past tasks),
        # return identity hook.
        Q = self._orthonormal_bases.get(layer_key)

        if Q is None or Q.shape[1] == 0:
            return lambda grad: grad

        # Q shape: (d_in, r_total)
        # Freeze Q in the closure to avoid recomputation every step.
        Q_frozen = Q.detach()

        def hook(grad: torch.Tensor) -> torch.Tensor:
            # grad shape: (r_t, d_in) — PEFT's lora_A.weight.grad
            # We need to project each row of grad (which lives in R^{d_in})
            # onto the orthogonal complement of Q's column space.
            #
            # For a single vector v ∈ R^{d_in}:
            #   v_proj = v - Q @ (Q^T @ v)
            #
            # For the matrix grad ∈ R^{r_t × d_in}, transpose and project:
            grad_T = grad.T  # (d_in, r_t)
            QtG = Q_frozen.T @ grad_T  # (r_total, r_t)
            projection = Q_frozen @ QtG  # (d_in, r_t)
            return (grad_T - projection).T  # (r_t, d_in)

        return hook

    # ─── State Management ─────────────────────────────────────────

    def state_dict(self) -> dict:
        """
        Serialize the registry state for checkpointing.

        Returns:
            Dictionary containing all stored A matrices and bases.
        """
        state = {
            "constraint_mode": self._constraint_mode,
            "task_order": list(self._task_order),
            "tasks": {
                task_id: {
                    layer_key: A.cpu()
                    for layer_key, A in task_dict.items()
                }
                for task_id, task_dict in self._stored_tasks.items()
            },
        }
        if self._constraint_mode in ("projection", "both"):
            state["orthonormal_bases"] = {
                layer_key: Q.cpu()
                for layer_key, Q in self._orthonormal_bases.items()
            }
        return state

    def load_state_dict(self, state: dict) -> None:
        """
        Restore the registry from a saved state.

        Args:
            state: Dictionary produced by state_dict().
        """
        self._constraint_mode = state["constraint_mode"]
        self._task_order = list(state["task_order"])
        self._stored_tasks = {
            task_id: {
                layer_key: A.to(self._device)
                for layer_key, A in task_dict.items()
            }
            for task_id, task_dict in state["tasks"].items()
        }
        if "orthonormal_bases" in state:
            self._orthonormal_bases = {
                layer_key: Q.to(self._device)
                for layer_key, Q in state["orthonormal_bases"].items()
            }
        else:
            self._orthonormal_bases = {}

    def to(self, device: torch.device | str) -> "SubspaceRegistry":
        """Move all internal tensors to the given device."""
        self._device = torch.device(device)
        for task_dict in self._stored_tasks.values():
            for layer_key in task_dict:
                task_dict[layer_key] = task_dict[layer_key].to(self._device)
        for layer_key in self._orthonormal_bases:
            self._orthonormal_bases[layer_key] = self._orthonormal_bases[layer_key].to(
                self._device
            )
        return self

    # ─── Internal ─────────────────────────────────────────────────

    def _recompute_basis(self, layer_key: str) -> None:
        """
        Recompute the orthonormal basis Q for a given layer from all stored A matrices.

        Collects all past A matrices for this layer, transposes them (since PEFT stores
        (r, d_in) but we need columns in R^{d_in}), concatenates, and runs QR decomposition.

        Result:
            self._orthonormal_bases[layer_key] = Q of shape (d_in, r_total)
            where Q's columns form an orthonormal basis for the union of all past
            tasks' A column spaces.
        """
        # Collect A^T matrices → each is (d_in, r_i)
        columns: list[torch.Tensor] = []
        for task_id in self._task_order:
            task_dict = self._stored_tasks[task_id]
            if layer_key in task_dict:
                A = task_dict[layer_key]  # (r_i, d_in)
                columns.append(A.T)  # (d_in, r_i)

        if not columns:
            self._orthonormal_bases[layer_key] = torch.empty(
                0, 0, device=self._device
            )
            return

        A_all = torch.cat(columns, dim=1)  # (d_in, r_total)
        # QR decomposition requires float32 on CPU
        # (not implemented for Half, and not available on MPS)
        orig_dtype = A_all.dtype
        orig_device = A_all.device
        Q, _R = torch.linalg.qr(
            A_all.float().cpu(), mode="reduced"
        )  # Q: (d_in, r_total)
        self._orthonormal_bases[layer_key] = Q.to(dtype=orig_dtype, device=orig_device)

    def __repr__(self) -> str:
        return (
            f"SubspaceRegistry("
            f"mode='{self._constraint_mode}', "
            f"tasks={self.num_tasks}, "
            f"layers={len(self.layer_keys)}, "
            f"device={self._device})"
        )
