"""
ForgettingEvaluator: Quantitative measurement of catastrophic forgetting.

Tracks an accuracy matrix A where A[i, j] = accuracy on task j after
training on task i. From this matrix, computes:
  - Average accuracy after all tasks
  - Backward transfer (forgetting) metric
  - Per-task accuracy history

Usage:
    evaluator = ForgettingEvaluator()
    # After training task 0
    evaluator.evaluate_all_past(model, {"task_0": loader_0}, current_task_idx=0)
    # After training task 1
    evaluator.evaluate_all_past(model, {"task_0": loader_0, "task_1": loader_1}, current_task_idx=1)
    # Compute metrics
    metrics = evaluator.compute_forgetting()

Reference:
  Lopez-Paz & Ranzato, "Gradient Episodic Memory for Continual Learning", NeurIPS 2017.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class ForgettingMetrics:
    """Results from forgetting analysis."""
    acc_matrix: list[list[float]]  # acc_matrix[i][j] = acc on task j after training task i
    avg_accuracy: float            # Average accuracy on all tasks after final task
    avg_forgetting: float          # Average forgetting across tasks
    backward_transfer: float       # Average backward transfer (negative = forgetting)
    per_task_forgetting: dict[str, float]  # {task_id: forgetting amount}
    task_ids: list[str]


class ForgettingEvaluator:
    """
    Evaluates catastrophic forgetting across sequentially learned tasks.

    Maintains an accuracy matrix that records performance on every past task
    after each new task is learned.

    Args:
        device: Device for evaluation.
    """

    def __init__(self, device: str = "cpu"):
        self._device = torch.device(device)
        self._acc_matrix: list[list[float]] = []  # [task_trained_idx][task_eval_idx]
        self._task_ids: list[str] = []

    @property
    def acc_matrix(self) -> list[list[float]]:
        return self._acc_matrix

    @property
    def task_ids(self) -> list[str]:
        return list(self._task_ids)

    def evaluate_task(
        self,
        model: nn.Module,
        task_id: str,
        dataloader: DataLoader,
    ) -> float:
        """
        Evaluate model accuracy on a single task.

        Args:
            model: The model to evaluate.
            task_id: Identifier for the task (for logging).
            dataloader: Data loader yielding (X, y) batches.

        Returns:
            Accuracy as a float in [0, 1].
        """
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
        return correct / max(total, 1)

    def evaluate_all_past(
        self,
        model: nn.Module,
        past_dataloaders: dict[str, DataLoader],
        current_task_idx: Optional[int] = None,
    ) -> dict[str, float]:
        """
        Evaluate model on all past tasks and record in the accuracy matrix.

        Call this after completing each task's training. The results are
        appended as a new row in the accuracy matrix.

        Args:
            model: The model after training on the current task.
            past_dataloaders: {task_id: DataLoader} for all tasks seen so far.
            current_task_idx: Optional index. If None, auto-increments.

        Returns:
            {task_id: accuracy} for each evaluated task.
        """
        # Update task_ids list with any new tasks
        for tid in past_dataloaders:
            if tid not in self._task_ids:
                self._task_ids.append(tid)

        # Evaluate all tasks in order
        accs = {}
        for tid in self._task_ids:
            if tid in past_dataloaders:
                accs[tid] = self.evaluate_task(model, tid, past_dataloaders[tid])
            else:
                accs[tid] = 0.0

        # Build row: accuracy on each task (indexed by position in _task_ids)
        row = [accs.get(tid, 0.0) for tid in self._task_ids]
        # Pad row to cover all tasks if needed
        self._acc_matrix.append(row)

        return accs

    def compute_forgetting(
        self,
        acc_matrix: Optional[list[list[float]]] = None,
    ) -> ForgettingMetrics:
        """
        Compute forgetting metrics from the accuracy matrix.

        Metrics:
          - avg_accuracy: Mean accuracy on all tasks after the last task.
          - avg_forgetting: Mean of max(a_best_j - a_final_j) over tasks j.
          - backward_transfer: Mean of (a_final_j - a_j_j) over tasks j < T.
          - per_task_forgetting: {task_id: max_past_acc - final_acc}.

        Args:
            acc_matrix: Optional external matrix. If None, uses internal one.

        Returns:
            ForgettingMetrics with all computed values.
        """
        if acc_matrix is None:
            acc_matrix = self._acc_matrix

        n_tasks = len(acc_matrix)
        if n_tasks == 0:
            return ForgettingMetrics(
                acc_matrix=[],
                avg_accuracy=0.0,
                avg_forgetting=0.0,
                backward_transfer=0.0,
                per_task_forgetting={},
                task_ids=list(self._task_ids),
            )

        # Pad rows to same length (some early rows may be shorter)
        max_cols = max(len(row) for row in acc_matrix)
        padded = []
        for row in acc_matrix:
            padded.append(row + [0.0] * (max_cols - len(row)))

        # Final row accuracies (after training on last task)
        final_accs = padded[-1]

        # Average accuracy after all tasks
        avg_accuracy = sum(final_accs[:n_tasks]) / n_tasks

        # Per-task forgetting: max accuracy seen - final accuracy
        per_task_forgetting = {}
        forgetting_values = []
        for j in range(min(n_tasks, max_cols)):
            # Best accuracy on task j across all checkpoints
            best_j = max(padded[i][j] for i in range(n_tasks) if j < len(padded[i]))
            final_j = final_accs[j] if j < len(final_accs) else 0.0
            forg = best_j - final_j
            tid = self._task_ids[j] if j < len(self._task_ids) else f"task_{j}"
            per_task_forgetting[tid] = forg
            if j < n_tasks - 1:  # Don't count last task (no forgetting possible)
                forgetting_values.append(forg)

        avg_forgetting = sum(forgetting_values) / max(len(forgetting_values), 1)

        # Backward transfer: a_{T,j} - a_{j,j} for j < T
        bt_values = []
        for j in range(n_tasks - 1):
            a_Tj = final_accs[j] if j < len(final_accs) else 0.0
            a_jj = padded[j][j] if j < len(padded[j]) else 0.0
            bt_values.append(a_Tj - a_jj)

        backward_transfer = sum(bt_values) / max(len(bt_values), 1)

        return ForgettingMetrics(
            acc_matrix=[list(row) for row in padded],
            avg_accuracy=avg_accuracy,
            avg_forgetting=avg_forgetting,
            backward_transfer=backward_transfer,
            per_task_forgetting=per_task_forgetting,
            task_ids=list(self._task_ids),
        )
