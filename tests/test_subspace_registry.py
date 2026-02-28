"""
Tests for SubspaceRegistry.

Tests cover:
  1. Basic registration and property access
  2. Regularization loss computation (Approach A)
  3. Gradient projection hooks (Approach B)
  4. Combined mode (Approach C)
  5. State dict save/load
  6. Edge cases and error handling
  7. Numerical stability
  8. Mathematical correctness of orthogonality
"""

import pytest
import torch
import math


# ─── Adjust path for direct execution ────────────────────────────
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from undelry_cl.subspace_registry import SubspaceRegistry


# ─── Fixtures ─────────────────────────────────────────────────────

@pytest.fixture
def simple_A_dicts():
    """Two tasks with simple A matrices for layer 'linear1'."""
    torch.manual_seed(42)
    d_in = 16
    r = 4
    A0 = torch.randn(r, d_in)
    A1 = torch.randn(r, d_in)
    return {
        "task_0": {"linear1": A0},
        "task_1": {"linear1": A1},
    }


@pytest.fixture
def orthogonal_A_dicts():
    """Two tasks with exactly orthogonal A matrices (via QR)."""
    d_in = 16
    r = 4
    # Generate a random (d_in, 2*r) matrix and QR-decompose
    M = torch.randn(d_in, 2 * r)
    Q, _ = torch.linalg.qr(M, mode="reduced")
    # First r columns → task 0, next r → task 1
    A0 = Q[:, :r].T  # (r, d_in) — PEFT convention
    A1 = Q[:, r:].T  # (r, d_in)
    return {
        "task_0": {"linear1": A0},
        "task_1": {"linear1": A1},
    }


# ═══════════════════════════════════════════════════════════════════
# 1. Basic Registration
# ═══════════════════════════════════════════════════════════════════

class TestRegistration:
    def test_empty_registry(self):
        reg = SubspaceRegistry()
        assert reg.num_tasks == 0
        assert reg.task_ids == []
        assert len(reg.layer_keys) == 0

    def test_register_one_task(self, simple_A_dicts):
        reg = SubspaceRegistry()
        reg.register_task("task_0", simple_A_dicts["task_0"])
        assert reg.num_tasks == 1
        assert reg.task_ids == ["task_0"]
        assert "linear1" in reg.layer_keys

    def test_register_multiple_tasks(self, simple_A_dicts):
        reg = SubspaceRegistry()
        reg.register_task("task_0", simple_A_dicts["task_0"])
        reg.register_task("task_1", simple_A_dicts["task_1"])
        assert reg.num_tasks == 2
        assert reg.task_ids == ["task_0", "task_1"]

    def test_duplicate_task_raises(self, simple_A_dicts):
        reg = SubspaceRegistry()
        reg.register_task("task_0", simple_A_dicts["task_0"])
        with pytest.raises(ValueError, match="already registered"):
            reg.register_task("task_0", simple_A_dicts["task_0"])

    def test_registered_tensors_are_detached(self, simple_A_dicts):
        """Registered A matrices must be independent of the source."""
        A_orig = simple_A_dicts["task_0"]["linear1"]
        A_orig.requires_grad_(True)
        reg = SubspaceRegistry()
        reg.register_task("task_0", {"linear1": A_orig})
        stored = reg._stored_tasks["task_0"]["linear1"]
        assert not stored.requires_grad
        # Mutating the original should not affect the stored copy
        A_orig.data.fill_(999.0)
        assert stored.max().item() != 999.0


# ═══════════════════════════════════════════════════════════════════
# 2. Regularization Loss (Approach A)
# ═══════════════════════════════════════════════════════════════════

class TestRegularizationLoss:
    def test_no_past_tasks_returns_zero(self):
        reg = SubspaceRegistry(constraint_mode="regularization")
        A_current = {"linear1": torch.randn(4, 16)}
        loss = reg.compute_orthogonal_loss(A_current)
        assert loss.item() == 0.0

    def test_loss_is_positive_for_nonorthogonal(self, simple_A_dicts):
        reg = SubspaceRegistry(constraint_mode="regularization")
        reg.register_task("task_0", simple_A_dicts["task_0"])
        loss = reg.compute_orthogonal_loss(simple_A_dicts["task_1"])
        assert loss.item() > 0.0

    def test_loss_is_near_zero_for_orthogonal(self, orthogonal_A_dicts):
        reg = SubspaceRegistry(constraint_mode="regularization")
        reg.register_task("task_0", orthogonal_A_dicts["task_0"])
        loss = reg.compute_orthogonal_loss(orthogonal_A_dicts["task_1"])
        assert loss.item() < 1e-10

    def test_loss_increases_with_overlap(self):
        """If current A is a copy of past A, loss should be maximal."""
        reg = SubspaceRegistry(constraint_mode="regularization")
        A = torch.randn(4, 16)
        reg.register_task("task_0", {"linear1": A})
        # Identical A → maximum overlap
        loss = reg.compute_orthogonal_loss({"linear1": A.clone()})
        assert loss.item() > 0.0

    def test_loss_is_differentiable(self, simple_A_dicts):
        """The loss must be differentiable w.r.t. the current A."""
        reg = SubspaceRegistry(constraint_mode="regularization")
        reg.register_task("task_0", simple_A_dicts["task_0"])
        A_current = simple_A_dicts["task_1"]["linear1"].clone().requires_grad_(True)
        loss = reg.compute_orthogonal_loss({"linear1": A_current})
        loss.backward()
        assert A_current.grad is not None
        assert A_current.grad.shape == A_current.shape

    def test_loss_formula_correctness(self):
        """Verify against hand-computed expected value."""
        # A_i = [[1, 0], [0, 1]]  (r=2, d_in=2), identity
        # A_t = [[1, 1], [1, -1]] (r=2, d_in=2)
        # O = A_i @ A_t^T = [[1,1],[1,-1]]
        # ||O||²_F = 1 + 1 + 1 + 1 = 4
        A_past = torch.eye(2)
        A_current = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
        reg = SubspaceRegistry(constraint_mode="regularization")
        reg.register_task("t0", {"l": A_past})
        loss = reg.compute_orthogonal_loss({"l": A_current})
        assert abs(loss.item() - 4.0) < 1e-6

    def test_loss_accumulates_over_tasks(self, simple_A_dicts):
        """Loss should sum contributions from all past tasks."""
        reg = SubspaceRegistry(constraint_mode="regularization")
        A_current = torch.randn(4, 16)

        reg.register_task("task_0", simple_A_dicts["task_0"])
        loss_1 = reg.compute_orthogonal_loss({"linear1": A_current}).item()

        reg.register_task("task_1", simple_A_dicts["task_1"])
        loss_2 = reg.compute_orthogonal_loss({"linear1": A_current}).item()

        assert loss_2 >= loss_1  # More past tasks → more constraints

    def test_mode_projection_only_raises(self):
        reg = SubspaceRegistry(constraint_mode="projection")
        with pytest.raises(RuntimeError, match="not available"):
            reg.compute_orthogonal_loss({"l": torch.randn(4, 16)})


# ═══════════════════════════════════════════════════════════════════
# 3. Gradient Projection (Approach B)
# ═══════════════════════════════════════════════════════════════════

class TestGradientProjection:
    def test_no_past_tasks_identity(self):
        reg = SubspaceRegistry(constraint_mode="projection")
        hook = reg.get_projection_hook("linear1")
        grad = torch.randn(4, 16)
        result = hook(grad)
        assert torch.allclose(result, grad)

    def test_projection_removes_past_component(self, orthogonal_A_dicts):
        """After projection, gradient should have zero component in past subspace."""
        reg = SubspaceRegistry(constraint_mode="projection")
        reg.register_task("task_0", orthogonal_A_dicts["task_0"])

        hook = reg.get_projection_hook("linear1")

        # Create a gradient that has components in both subspaces
        A0 = orthogonal_A_dicts["task_0"]["linear1"]  # (r, d_in)
        grad = A0.clone()  # gradient fully in past subspace

        projected = hook(grad)

        # The projected gradient should be near zero
        assert projected.norm().item() < 1e-5

    def test_projection_preserves_orthogonal_component(self, orthogonal_A_dicts):
        """Components orthogonal to past subspace should be preserved."""
        reg = SubspaceRegistry(constraint_mode="projection")
        reg.register_task("task_0", orthogonal_A_dicts["task_0"])

        hook = reg.get_projection_hook("linear1")

        # A1 is orthogonal to A0 → should be fully preserved
        A1 = orthogonal_A_dicts["task_1"]["linear1"]  # (r, d_in)
        projected = hook(A1)

        assert torch.allclose(projected, A1, atol=1e-5)

    def test_projection_is_idempotent(self, simple_A_dicts):
        """Applying projection twice should give the same result."""
        reg = SubspaceRegistry(constraint_mode="projection")
        reg.register_task("task_0", simple_A_dicts["task_0"])

        hook = reg.get_projection_hook("linear1")
        grad = torch.randn(4, 16)

        proj1 = hook(grad)
        proj2 = hook(proj1)

        assert torch.allclose(proj1, proj2, atol=1e-5)

    def test_projection_output_is_orthogonal_to_past(self, simple_A_dicts):
        """Projected gradient rows should be orthogonal to all past A rows."""
        reg = SubspaceRegistry(constraint_mode="projection")
        reg.register_task("task_0", simple_A_dicts["task_0"])

        hook = reg.get_projection_hook("linear1")
        grad = torch.randn(4, 16)
        projected = hook(grad)

        A0 = simple_A_dicts["task_0"]["linear1"]  # (r, d_in)
        # Each row of projected should be orthogonal to each row of A0
        overlap = projected @ A0.T  # (r_t, r_0)
        assert overlap.abs().max().item() < 1e-4

    def test_mode_regularization_only_raises(self):
        reg = SubspaceRegistry(constraint_mode="regularization")
        with pytest.raises(RuntimeError, match="not available"):
            reg.get_projection_hook("l")

    def test_projection_with_multiple_tasks(self, simple_A_dicts):
        """Projection should remove components from ALL past tasks."""
        reg = SubspaceRegistry(constraint_mode="projection")
        reg.register_task("task_0", simple_A_dicts["task_0"])
        reg.register_task("task_1", simple_A_dicts["task_1"])

        hook = reg.get_projection_hook("linear1")
        grad = torch.randn(4, 16)
        projected = hook(grad)

        # Check orthogonality to both past tasks
        for tid in ["task_0", "task_1"]:
            A = reg._stored_tasks[tid]["linear1"]
            overlap = projected @ A.T
            assert overlap.abs().max().item() < 1e-4


# ═══════════════════════════════════════════════════════════════════
# 4. Combined Mode (Approach C)
# ═══════════════════════════════════════════════════════════════════

class TestCombinedMode:
    def test_both_methods_available(self, simple_A_dicts):
        reg = SubspaceRegistry(constraint_mode="both")
        reg.register_task("task_0", simple_A_dicts["task_0"])

        # Both should work without raising
        loss = reg.compute_orthogonal_loss(simple_A_dicts["task_1"])
        assert loss.item() > 0.0

        hook = reg.get_projection_hook("linear1")
        grad = torch.randn(4, 16)
        projected = hook(grad)
        assert projected.shape == grad.shape


# ═══════════════════════════════════════════════════════════════════
# 5. State Dict Save/Load
# ═══════════════════════════════════════════════════════════════════

class TestStateDict:
    def test_roundtrip(self, simple_A_dicts):
        reg = SubspaceRegistry(constraint_mode="both")
        reg.register_task("task_0", simple_A_dicts["task_0"])

        state = reg.state_dict()

        reg2 = SubspaceRegistry()
        reg2.load_state_dict(state)

        assert reg2.num_tasks == 1
        assert reg2.task_ids == ["task_0"]
        assert reg2.constraint_mode == "both"

        A_orig = reg._stored_tasks["task_0"]["linear1"]
        A_loaded = reg2._stored_tasks["task_0"]["linear1"]
        assert torch.allclose(A_orig.cpu(), A_loaded.cpu())

    def test_loaded_registry_produces_same_loss(self, simple_A_dicts):
        reg = SubspaceRegistry(constraint_mode="regularization")
        reg.register_task("task_0", simple_A_dicts["task_0"])

        A_current = simple_A_dicts["task_1"]
        loss_orig = reg.compute_orthogonal_loss(A_current).item()

        state = reg.state_dict()
        reg2 = SubspaceRegistry()
        reg2.load_state_dict(state)

        loss_loaded = reg2.compute_orthogonal_loss(A_current).item()
        assert abs(loss_orig - loss_loaded) < 1e-6


# ═══════════════════════════════════════════════════════════════════
# 6. Edge Cases
# ═══════════════════════════════════════════════════════════════════

class TestEdgeCases:
    def test_single_rank(self):
        """r=1 should work correctly."""
        reg = SubspaceRegistry(constraint_mode="both")
        A0 = torch.randn(1, 8)
        A1 = torch.randn(1, 8)
        reg.register_task("t0", {"l": A0})

        loss = reg.compute_orthogonal_loss({"l": A1})
        assert loss.item() >= 0.0

        hook = reg.get_projection_hook("l")
        grad = torch.randn(1, 8)
        proj = hook(grad)
        assert proj.shape == (1, 8)

    def test_multiple_layers(self):
        """Registry should handle multiple layers independently."""
        reg = SubspaceRegistry(constraint_mode="regularization")
        A_dict = {
            "layer1": torch.randn(4, 16),
            "layer2": torch.randn(4, 32),
        }
        reg.register_task("t0", A_dict)

        assert "layer1" in reg.layer_keys
        assert "layer2" in reg.layer_keys

        current = {
            "layer1": torch.randn(4, 16),
            "layer2": torch.randn(4, 32),
        }
        loss = reg.compute_orthogonal_loss(current)
        assert loss.item() >= 0.0

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="constraint_mode"):
            SubspaceRegistry(constraint_mode="invalid")

    def test_repr(self):
        reg = SubspaceRegistry(constraint_mode="both")
        s = repr(reg)
        assert "both" in s
        assert "tasks=0" in s


# ═══════════════════════════════════════════════════════════════════
# 7. Numerical Stability
# ═══════════════════════════════════════════════════════════════════

class TestNumericalStability:
    def test_many_tasks(self):
        """Registry should remain stable with many tasks (up to r_total ~ d_in)."""
        d_in = 32
        r = 2
        n_tasks = 10  # r_total = 20 < d_in = 32
        reg = SubspaceRegistry(constraint_mode="projection")

        for i in range(n_tasks):
            A = torch.randn(r, d_in)
            reg.register_task(f"task_{i}", {"l": A})

        # Q should still be orthonormal
        Q = reg._orthonormal_bases["l"]
        QtQ = Q.T @ Q  # should be identity
        assert torch.allclose(QtQ, torch.eye(Q.shape[1]), atol=1e-5)

    def test_nearly_collinear_inputs(self):
        """A matrices that are nearly collinear should not crash QR."""
        d_in = 16
        r = 4
        A_base = torch.randn(r, d_in)

        reg = SubspaceRegistry(constraint_mode="projection")
        reg.register_task("t0", {"l": A_base})
        # Add a slightly perturbed copy
        A_perturbed = A_base + 1e-6 * torch.randn(r, d_in)
        reg.register_task("t1", {"l": A_perturbed})

        Q = reg._orthonormal_bases["l"]
        # Should not crash; Q should be valid (though rank may be reduced)
        assert Q.shape[0] == d_in
        assert not torch.any(torch.isnan(Q))

    def test_large_dimensions(self):
        """Smoke test with realistic dimensions (d_in=1024, r=8)."""
        d_in = 1024
        r = 8
        reg = SubspaceRegistry(constraint_mode="both")

        A0 = torch.randn(r, d_in)
        A1 = torch.randn(r, d_in)
        reg.register_task("t0", {"l": A0})

        loss = reg.compute_orthogonal_loss({"l": A1})
        assert loss.item() >= 0.0
        assert not torch.isnan(loss)

        hook = reg.get_projection_hook("l")
        grad = torch.randn(r, d_in)
        proj = hook(grad)
        assert proj.shape == (r, d_in)
        assert not torch.any(torch.isnan(proj))


# ═══════════════════════════════════════════════════════════════════
# 8. Mathematical Correctness
# ═══════════════════════════════════════════════════════════════════

class TestMathematicalCorrectness:
    def test_orthogonal_loss_equals_frobenius_norm_squared(self):
        """
        L_orth = ||A_i @ A_t^T||²_F
        Verify this matches element-wise sum of squares.
        """
        A_i = torch.randn(3, 10)
        A_t = torch.randn(4, 10)
        O = A_i @ A_t.T  # (3, 4)
        expected = (O ** 2).sum().item()

        reg = SubspaceRegistry(constraint_mode="regularization")
        reg.register_task("t0", {"l": A_i})
        loss = reg.compute_orthogonal_loss({"l": A_t}).item()

        assert abs(loss - expected) < 1e-5

    def test_projection_satisfies_P_squared_equals_P(self):
        """
        The projection P = I - Q @ Q^T is idempotent: P² = P.
        This means applying the hook twice gives the same result.
        """
        d_in = 16
        r = 4
        reg = SubspaceRegistry(constraint_mode="projection")
        reg.register_task("t0", {"l": torch.randn(r, d_in)})

        hook = reg.get_projection_hook("l")
        v = torch.randn(r, d_in)

        p1 = hook(v)
        p2 = hook(p1)
        assert torch.allclose(p1, p2, atol=1e-5)

    def test_gradient_projection_preserves_norm_bound(self):
        """
        ||P @ v|| <= ||v|| since projection can only reduce norm.
        """
        d_in = 32
        r = 4
        reg = SubspaceRegistry(constraint_mode="projection")
        reg.register_task("t0", {"l": torch.randn(r, d_in)})

        hook = reg.get_projection_hook("l")

        for _ in range(10):
            v = torch.randn(r, d_in)
            pv = hook(v)
            assert pv.norm().item() <= v.norm().item() + 1e-5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
