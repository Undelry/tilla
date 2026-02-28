"""
Tests for OrthoLoRALinear.

Since PEFT is not available in this environment, we mock the LoRA structure
by creating nn.Modules with lora_A/lora_B attributes matching PEFT's convention.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
import torch.nn as nn
from undelry_cl.subspace_registry import SubspaceRegistry
from undelry_cl.ortho_lora_linear import OrthoLoRALinear


# ─── Mock LoRA Structure ──────────────────────────────────────────

class MockLoRALinear(nn.Module):
    """
    Mimics PEFT's LoRA-injected nn.Linear structure.
    
    After PEFT injection, a Linear layer looks like:
        module.lora_A = ModuleDict({ adapter_name: Linear(d_in, r, bias=False) })
        module.lora_B = ModuleDict({ adapter_name: Linear(r, d_out, bias=False) })
    """
    
    def __init__(self, d_in: int, d_out: int, r: int, adapter_name: str = "default"):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d_out, d_in))
        self.lora_A = nn.ModuleDict({
            adapter_name: nn.Linear(d_in, r, bias=False)
        })
        self.lora_B = nn.ModuleDict({
            adapter_name: nn.Linear(r, d_out, bias=False)
        })
    
    def add_adapter(self, adapter_name: str, r: int):
        d_in = self.weight.shape[1]
        d_out = self.weight.shape[0]
        self.lora_A[adapter_name] = nn.Linear(d_in, r, bias=False)
        self.lora_B[adapter_name] = nn.Linear(r, d_out, bias=False)
    
    def forward(self, x):
        base = x @ self.weight.T
        for name in self.lora_A:
            if self.lora_A[name].weight.requires_grad:
                a = self.lora_A[name](x)
                b = self.lora_B[name](a)
                base = base + b
        return base


class MockModel(nn.Module):
    """A simple model with two LoRA-augmented linear layers."""
    
    def __init__(self, d_in=16, d_hidden=32, d_out=4, r=4, adapter_name="default"):
        super().__init__()
        self.linear1 = MockLoRALinear(d_in, d_hidden, r, adapter_name)
        self.linear2 = MockLoRALinear(d_hidden, d_out, r, adapter_name)
    
    def add_adapter(self, adapter_name: str, r: int = 4):
        self.linear1.add_adapter(adapter_name, r)
        self.linear2.add_adapter(adapter_name, r)
    
    def forward(self, x):
        h = torch.relu(self.linear1(x))
        return self.linear2(h)


# ─── Tests ────────────────────────────────────────────────────────

class TestExtractLoraA(unittest.TestCase):
    def test_extract_default_adapter(self):
        model = MockModel(d_in=16, d_hidden=32, d_out=4, r=4)
        reg = SubspaceRegistry()
        ortho = OrthoLoRALinear(reg)
        
        A_dict = ortho.extract_lora_A(model, adapter_name="default")
        self.assertEqual(len(A_dict), 2)  # linear1, linear2
        
        for key, A in A_dict.items():
            self.assertEqual(A.shape[0], 4)  # r = 4

    def test_extract_specific_adapter(self):
        model = MockModel(r=4, adapter_name="task_0")
        model.add_adapter("task_1", r=4)
        
        reg = SubspaceRegistry()
        ortho = OrthoLoRALinear(reg)
        
        A_0 = ortho.extract_lora_A(model, "task_0")
        A_1 = ortho.extract_lora_A(model, "task_1")
        
        self.assertEqual(len(A_0), 2)
        self.assertEqual(len(A_1), 2)

    def test_target_modules_filter(self):
        model = MockModel(r=4)
        reg = SubspaceRegistry()
        ortho = OrthoLoRALinear(reg, target_modules=["linear1"])
        
        A_dict = ortho.extract_lora_A(model, "default")
        self.assertEqual(len(A_dict), 1)
        self.assertTrue(any("linear1" in k for k in A_dict))


class TestTaskLifecycle(unittest.TestCase):
    def test_prepare_and_complete(self):
        model = MockModel(r=4, adapter_name="task_0")
        reg = SubspaceRegistry(constraint_mode="regularization")
        ortho = OrthoLoRALinear(reg)
        
        ortho.prepare_task(model, "task_0", "task_0")
        self.assertEqual(ortho.current_task_id, "task_0")
        
        ortho.complete_task(model, "task_0", "task_0")
        self.assertIsNone(ortho.current_task_id)
        self.assertEqual(reg.num_tasks, 1)
        self.assertIn("task_0", reg.task_ids)

    def test_complete_freezes_adapter(self):
        model = MockModel(r=4, adapter_name="task_0")
        reg = SubspaceRegistry(constraint_mode="regularization")
        ortho = OrthoLoRALinear(reg)
        
        # Before: params are trainable
        for name, module in model.named_modules():
            if hasattr(module, "lora_A") and "task_0" in module.lora_A:
                self.assertTrue(module.lora_A["task_0"].weight.requires_grad)
        
        ortho.prepare_task(model, "task_0", "task_0")
        ortho.complete_task(model, "task_0", "task_0")
        
        # After: params are frozen
        for name, module in model.named_modules():
            if hasattr(module, "lora_A") and "task_0" in module.lora_A:
                self.assertFalse(module.lora_A["task_0"].weight.requires_grad)
                self.assertFalse(module.lora_B["task_0"].weight.requires_grad)


class TestLossComputation(unittest.TestCase):
    def test_no_past_tasks_zero_loss(self):
        model = MockModel(r=4, adapter_name="task_0")
        reg = SubspaceRegistry(constraint_mode="regularization")
        ortho = OrthoLoRALinear(reg)
        
        loss = ortho.compute_loss(model, "task_0")
        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_with_past_task_positive_loss(self):
        torch.manual_seed(42)
        model = MockModel(r=4, adapter_name="task_0")
        reg = SubspaceRegistry(constraint_mode="regularization")
        ortho = OrthoLoRALinear(reg)
        
        # Complete task 0
        ortho.prepare_task(model, "task_0", "task_0")
        ortho.complete_task(model, "task_0", "task_0")
        
        # Add task 1
        model.add_adapter("task_1", r=4)
        loss = ortho.compute_loss(model, "task_1")
        self.assertGreater(loss.item(), 0.0)

    def test_loss_is_differentiable(self):
        torch.manual_seed(42)
        model = MockModel(r=4, adapter_name="task_0")
        reg = SubspaceRegistry(constraint_mode="regularization")
        ortho = OrthoLoRALinear(reg)
        
        ortho.prepare_task(model, "task_0", "task_0")
        ortho.complete_task(model, "task_0", "task_0")
        
        model.add_adapter("task_1", r=4)
        loss = ortho.compute_loss(model, "task_1")
        loss.backward()
        
        # Check that gradients flow to task_1's A matrices
        for name, module in model.named_modules():
            if hasattr(module, "lora_A") and "task_1" in module.lora_A:
                grad = module.lora_A["task_1"].weight.grad
                self.assertIsNotNone(grad)


class TestGradientProjectionIntegration(unittest.TestCase):
    def test_hooks_attached_on_prepare(self):
        model = MockModel(r=4, adapter_name="task_0")
        reg = SubspaceRegistry(constraint_mode="projection")
        ortho = OrthoLoRALinear(reg)
        
        # Complete task 0
        ortho.prepare_task(model, "task_0", "task_0")
        ortho.complete_task(model, "task_0", "task_0")
        
        # Prepare task 1 — hooks should be attached
        model.add_adapter("task_1", r=4)
        ortho.prepare_task(model, "task_1", "task_1")
        self.assertGreater(len(ortho._hooks), 0)

    def test_hooks_removed_on_complete(self):
        model = MockModel(r=4, adapter_name="task_0")
        reg = SubspaceRegistry(constraint_mode="projection")
        ortho = OrthoLoRALinear(reg)
        
        ortho.prepare_task(model, "task_0", "task_0")
        ortho.complete_task(model, "task_0", "task_0")
        
        model.add_adapter("task_1", r=4)
        ortho.prepare_task(model, "task_1", "task_1")
        self.assertGreater(len(ortho._hooks), 0)
        
        ortho.complete_task(model, "task_1", "task_1")
        self.assertEqual(len(ortho._hooks), 0)

    def test_projected_gradients_orthogonal(self):
        """End-to-end test: after backward, gradients should be orthogonal to past subspace."""
        torch.manual_seed(42)
        d_in, d_hidden, d_out, r = 16, 32, 4, 4
        
        model = MockModel(d_in, d_hidden, d_out, r, adapter_name="task_0")
        reg = SubspaceRegistry(constraint_mode="projection")
        ortho = OrthoLoRALinear(reg)
        
        # Train and complete task 0
        ortho.prepare_task(model, "task_0", "task_0")
        
        # Store A matrices before completing
        A0_dict = {}
        for name, module in model.named_modules():
            if hasattr(module, "lora_A") and "task_0" in module.lora_A:
                A0_dict[name] = module.lora_A["task_0"].weight.data.clone()
        
        ortho.complete_task(model, "task_0", "task_0")
        
        # Prepare task 1 with projection hooks
        model.add_adapter("task_1", r=r)
        ortho.prepare_task(model, "task_1", "task_1")
        
        # Forward + backward to trigger hooks
        x = torch.randn(8, d_in)
        y = torch.randint(0, d_out, (8,))
        out = model(x)
        loss = nn.functional.cross_entropy(out, y)
        loss.backward()
        
        # Check: gradients of task_1's A should be orthogonal to task_0's A
        for name, module in model.named_modules():
            if hasattr(module, "lora_A") and "task_1" in module.lora_A:
                grad = module.lora_A["task_1"].weight.grad
                if grad is not None and name in A0_dict:
                    A0 = A0_dict[name]
                    overlap = grad @ A0.T  # should be ~zero
                    self.assertLess(
                        overlap.abs().max().item(), 1e-3,
                        f"Gradient not orthogonal to past subspace at {name}"
                    )


class TestCombinedModeIntegration(unittest.TestCase):
    def test_full_two_task_workflow(self):
        """
        End-to-end: task_0 → complete → task_1 with both regularization + projection.
        """
        torch.manual_seed(42)
        d_in, d_hidden, d_out, r = 16, 32, 4, 4
        lambda_orth = 0.1
        
        model = MockModel(d_in, d_hidden, d_out, r, adapter_name="task_0")
        reg = SubspaceRegistry(constraint_mode="both")
        ortho = OrthoLoRALinear(reg)
        
        # ── Task 0 ──
        ortho.prepare_task(model, "task_0", "task_0")
        
        # Simulate one training step
        x = torch.randn(8, d_in)
        y = torch.randint(0, d_out, (8,))
        out = model(x)
        task_loss = nn.functional.cross_entropy(out, y)
        orth_loss = ortho.compute_loss(model, "task_0")
        total = task_loss + lambda_orth * orth_loss
        total.backward()
        
        # No past tasks → orth_loss should be zero
        self.assertAlmostEqual(orth_loss.item(), 0.0, places=5)
        
        ortho.complete_task(model, "task_0", "task_0")
        self.assertEqual(reg.num_tasks, 1)
        
        # ── Task 1 ──
        model.add_adapter("task_1", r=r)
        ortho.prepare_task(model, "task_1", "task_1")
        
        model.zero_grad()
        out = model(x)
        task_loss = nn.functional.cross_entropy(out, y)
        orth_loss = ortho.compute_loss(model, "task_1")
        total = task_loss + lambda_orth * orth_loss
        total.backward()
        
        # With past task → orth_loss should be positive
        self.assertGreater(orth_loss.item(), 0.0)
        
        ortho.complete_task(model, "task_1", "task_1")
        self.assertEqual(reg.num_tasks, 2)


class TestRepr(unittest.TestCase):
    def test_repr(self):
        reg = SubspaceRegistry(constraint_mode="both")
        ortho = OrthoLoRALinear(reg)
        s = repr(ortho)
        self.assertIn("OrthoLoRALinear", s)
        self.assertIn("current_task=None", s)


if __name__ == "__main__":
    unittest.main(verbosity=2)
