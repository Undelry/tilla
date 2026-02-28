"""
SubspaceRegistry Unit Tests — stdlib unittest version (no pytest needed).
"""

import sys
import unittest
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
from undelry_cl.subspace_registry import SubspaceRegistry


class TestRegistration(unittest.TestCase):
    def test_empty_registry(self):
        reg = SubspaceRegistry()
        self.assertEqual(reg.num_tasks, 0)
        self.assertEqual(reg.task_ids, [])

    def test_register_one_task(self):
        reg = SubspaceRegistry()
        reg.register_task("t0", {"l1": torch.randn(4, 16)})
        self.assertEqual(reg.num_tasks, 1)
        self.assertIn("l1", reg.layer_keys)

    def test_register_multiple_tasks(self):
        reg = SubspaceRegistry()
        reg.register_task("t0", {"l1": torch.randn(4, 16)})
        reg.register_task("t1", {"l1": torch.randn(4, 16)})
        self.assertEqual(reg.num_tasks, 2)
        self.assertEqual(reg.task_ids, ["t0", "t1"])

    def test_duplicate_task_raises(self):
        reg = SubspaceRegistry()
        reg.register_task("t0", {"l1": torch.randn(4, 16)})
        with self.assertRaises(ValueError):
            reg.register_task("t0", {"l1": torch.randn(4, 16)})

    def test_registered_tensors_are_detached(self):
        A = torch.randn(4, 16, requires_grad=True)
        reg = SubspaceRegistry()
        reg.register_task("t0", {"l": A})
        stored = reg._stored_tasks["t0"]["l"]
        self.assertFalse(stored.requires_grad)
        A.data.fill_(999.0)
        self.assertNotAlmostEqual(stored.max().item(), 999.0)


class TestRegularizationLoss(unittest.TestCase):
    def test_no_past_tasks_returns_zero(self):
        reg = SubspaceRegistry(constraint_mode="regularization")
        loss = reg.compute_orthogonal_loss({"l": torch.randn(4, 16)})
        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_loss_positive_for_random(self):
        torch.manual_seed(42)
        reg = SubspaceRegistry(constraint_mode="regularization")
        reg.register_task("t0", {"l": torch.randn(4, 16)})
        loss = reg.compute_orthogonal_loss({"l": torch.randn(4, 16)})
        self.assertGreater(loss.item(), 0.0)

    def test_loss_near_zero_for_orthogonal(self):
        d_in, r = 16, 4
        M = torch.randn(d_in, 2 * r)
        Q, _ = torch.linalg.qr(M, mode="reduced")
        A0 = Q[:, :r].T
        A1 = Q[:, r:].T

        reg = SubspaceRegistry(constraint_mode="regularization")
        reg.register_task("t0", {"l": A0})
        loss = reg.compute_orthogonal_loss({"l": A1})
        self.assertLess(loss.item(), 1e-10)

    def test_loss_formula_correctness(self):
        A_past = torch.eye(2)
        A_current = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
        reg = SubspaceRegistry(constraint_mode="regularization")
        reg.register_task("t0", {"l": A_past})
        loss = reg.compute_orthogonal_loss({"l": A_current})
        self.assertAlmostEqual(loss.item(), 4.0, places=5)

    def test_loss_is_differentiable(self):
        torch.manual_seed(42)
        reg = SubspaceRegistry(constraint_mode="regularization")
        reg.register_task("t0", {"l": torch.randn(4, 16)})
        A_cur = torch.randn(4, 16, requires_grad=True)
        loss = reg.compute_orthogonal_loss({"l": A_cur})
        loss.backward()
        self.assertIsNotNone(A_cur.grad)
        self.assertEqual(A_cur.grad.shape, A_cur.shape)

    def test_loss_accumulates_over_tasks(self):
        torch.manual_seed(42)
        A_cur = torch.randn(4, 16)
        reg = SubspaceRegistry(constraint_mode="regularization")

        reg.register_task("t0", {"l": torch.randn(4, 16)})
        loss1 = reg.compute_orthogonal_loss({"l": A_cur}).item()

        reg.register_task("t1", {"l": torch.randn(4, 16)})
        loss2 = reg.compute_orthogonal_loss({"l": A_cur}).item()

        self.assertGreaterEqual(loss2, loss1)

    def test_mode_projection_only_raises(self):
        reg = SubspaceRegistry(constraint_mode="projection")
        with self.assertRaises(RuntimeError):
            reg.compute_orthogonal_loss({"l": torch.randn(4, 16)})


class TestGradientProjection(unittest.TestCase):
    def test_no_past_tasks_identity(self):
        reg = SubspaceRegistry(constraint_mode="projection")
        hook = reg.get_projection_hook("l")
        grad = torch.randn(4, 16)
        result = hook(grad)
        self.assertTrue(torch.allclose(result, grad))

    def test_projection_removes_past_component(self):
        d_in, r = 16, 4
        M = torch.randn(d_in, 2 * r)
        Q, _ = torch.linalg.qr(M, mode="reduced")
        A0 = Q[:, :r].T  # (r, d_in)

        reg = SubspaceRegistry(constraint_mode="projection")
        reg.register_task("t0", {"l": A0})

        hook = reg.get_projection_hook("l")
        projected = hook(A0.clone())
        self.assertLess(projected.norm().item(), 1e-5)

    def test_projection_preserves_orthogonal(self):
        d_in, r = 16, 4
        M = torch.randn(d_in, 2 * r)
        Q, _ = torch.linalg.qr(M, mode="reduced")
        A0 = Q[:, :r].T
        A1 = Q[:, r:].T

        reg = SubspaceRegistry(constraint_mode="projection")
        reg.register_task("t0", {"l": A0})

        hook = reg.get_projection_hook("l")
        projected = hook(A1)
        self.assertTrue(torch.allclose(projected, A1, atol=1e-5))

    def test_projection_is_idempotent(self):
        torch.manual_seed(42)
        reg = SubspaceRegistry(constraint_mode="projection")
        reg.register_task("t0", {"l": torch.randn(4, 16)})

        hook = reg.get_projection_hook("l")
        grad = torch.randn(4, 16)
        p1 = hook(grad)
        p2 = hook(p1)
        self.assertTrue(torch.allclose(p1, p2, atol=1e-5))

    def test_projection_output_orthogonal_to_past(self):
        torch.manual_seed(42)
        A0 = torch.randn(4, 16)
        reg = SubspaceRegistry(constraint_mode="projection")
        reg.register_task("t0", {"l": A0})

        hook = reg.get_projection_hook("l")
        grad = torch.randn(4, 16)
        projected = hook(grad)

        overlap = projected @ A0.T
        self.assertLess(overlap.abs().max().item(), 1e-4)

    def test_projection_with_multiple_tasks(self):
        torch.manual_seed(42)
        A0 = torch.randn(4, 16)
        A1 = torch.randn(4, 16)
        reg = SubspaceRegistry(constraint_mode="projection")
        reg.register_task("t0", {"l": A0})
        reg.register_task("t1", {"l": A1})

        hook = reg.get_projection_hook("l")
        grad = torch.randn(4, 16)
        projected = hook(grad)

        for A_past in [A0, A1]:
            overlap = projected @ A_past.T
            self.assertLess(overlap.abs().max().item(), 1e-3)

    def test_projection_reduces_norm(self):
        torch.manual_seed(42)
        reg = SubspaceRegistry(constraint_mode="projection")
        reg.register_task("t0", {"l": torch.randn(4, 32)})

        hook = reg.get_projection_hook("l")
        for _ in range(10):
            v = torch.randn(4, 32)
            pv = hook(v)
            self.assertLessEqual(pv.norm().item(), v.norm().item() + 1e-5)

    def test_mode_regularization_only_raises(self):
        reg = SubspaceRegistry(constraint_mode="regularization")
        with self.assertRaises(RuntimeError):
            reg.get_projection_hook("l")


class TestCombinedMode(unittest.TestCase):
    def test_both_methods_available(self):
        torch.manual_seed(42)
        reg = SubspaceRegistry(constraint_mode="both")
        reg.register_task("t0", {"l": torch.randn(4, 16)})

        loss = reg.compute_orthogonal_loss({"l": torch.randn(4, 16)})
        self.assertGreater(loss.item(), 0.0)

        hook = reg.get_projection_hook("l")
        grad = torch.randn(4, 16)
        projected = hook(grad)
        self.assertEqual(projected.shape, (4, 16))


class TestStateDict(unittest.TestCase):
    def test_roundtrip(self):
        torch.manual_seed(42)
        reg = SubspaceRegistry(constraint_mode="both")
        A0 = torch.randn(4, 16)
        reg.register_task("t0", {"l": A0})

        state = reg.state_dict()
        reg2 = SubspaceRegistry()
        reg2.load_state_dict(state)

        self.assertEqual(reg2.num_tasks, 1)
        self.assertEqual(reg2.constraint_mode, "both")
        stored = reg2._stored_tasks["t0"]["l"]
        self.assertTrue(torch.allclose(A0, stored))

    def test_loaded_loss_matches(self):
        torch.manual_seed(42)
        reg = SubspaceRegistry(constraint_mode="regularization")
        reg.register_task("t0", {"l": torch.randn(4, 16)})

        A_cur = {"l": torch.randn(4, 16)}
        loss_orig = reg.compute_orthogonal_loss(A_cur).item()

        state = reg.state_dict()
        reg2 = SubspaceRegistry()
        reg2.load_state_dict(state)
        loss_loaded = reg2.compute_orthogonal_loss(A_cur).item()

        self.assertAlmostEqual(loss_orig, loss_loaded, places=5)


class TestNumericalStability(unittest.TestCase):
    def test_many_tasks_qr_stable(self):
        d_in, r, n_tasks = 32, 2, 10
        reg = SubspaceRegistry(constraint_mode="projection")
        for i in range(n_tasks):
            reg.register_task(f"t{i}", {"l": torch.randn(r, d_in)})

        Q = reg._orthonormal_bases["l"]
        QtQ = Q.T @ Q
        self.assertTrue(torch.allclose(QtQ, torch.eye(Q.shape[1]), atol=1e-5))

    def test_large_dimensions(self):
        d_in, r = 1024, 8
        reg = SubspaceRegistry(constraint_mode="both")
        reg.register_task("t0", {"l": torch.randn(r, d_in)})

        loss = reg.compute_orthogonal_loss({"l": torch.randn(r, d_in)})
        self.assertFalse(torch.isnan(loss))

        hook = reg.get_projection_hook("l")
        proj = hook(torch.randn(r, d_in))
        self.assertFalse(torch.any(torch.isnan(proj)))


class TestEdgeCases(unittest.TestCase):
    def test_single_rank(self):
        reg = SubspaceRegistry(constraint_mode="both")
        reg.register_task("t0", {"l": torch.randn(1, 8)})
        loss = reg.compute_orthogonal_loss({"l": torch.randn(1, 8)})
        self.assertGreaterEqual(loss.item(), 0.0)

        hook = reg.get_projection_hook("l")
        proj = hook(torch.randn(1, 8))
        self.assertEqual(proj.shape, (1, 8))

    def test_multiple_layers(self):
        reg = SubspaceRegistry(constraint_mode="regularization")
        reg.register_task("t0", {"l1": torch.randn(4, 16), "l2": torch.randn(4, 32)})
        loss = reg.compute_orthogonal_loss({"l1": torch.randn(4, 16), "l2": torch.randn(4, 32)})
        self.assertGreaterEqual(loss.item(), 0.0)

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            SubspaceRegistry(constraint_mode="invalid")

    def test_repr(self):
        reg = SubspaceRegistry(constraint_mode="both")
        s = repr(reg)
        self.assertIn("both", s)
        self.assertIn("tasks=0", s)


if __name__ == "__main__":
    unittest.main(verbosity=2)
