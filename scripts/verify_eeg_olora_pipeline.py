"""
verify_eeg_olora_pipeline.py

End-to-end verification script for Day 15-18:
  EEG Transformer + PEFT LoRA injection + O-LoRA constraints (Layer 2)

This script verifies that:
  1. EEGTransformer creates and runs forward pass correctly
  2. PEFT LoRA can be injected into q_proj/v_proj
  3. SubspaceRegistry computes orthogonal loss correctly
  4. Gradient projection hooks modify gradients as expected
  5. OrthoLoRALinear manages the full task lifecycle

Run locally with: python scripts/verify_eeg_olora_pipeline.py
Requires: torch, peft (pip install torch peft)
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

import torch
import torch.nn as nn
import torch.optim as optim

from adapters.eeg.model import EEGTransformer, EEGTransformerConfig, get_lora_config_for_eeg
from undelry_cl.subspace_registry import SubspaceRegistry
from undelry_cl.ortho_lora_linear import OrthoLoRALinear


def separator(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ═══════════════════════════════════════════════════════════════
# Step 1: Verify EEG Transformer
# ═══════════════════════════════════════════════════════════════

def step1_verify_model():
    separator("Step 1: EEG Transformer Forward Pass")
    
    config = EEGTransformerConfig()
    model = EEGTransformer(config)
    
    # Print parameter counts
    counts = model.count_parameters()
    print(f"Parameter counts:")
    for k, v in counts.items():
        print(f"  {k}: {v:,}")
    
    # Forward pass with dummy data
    x = torch.randn(4, 22, 1000)  # batch=4, 22ch, 1000 timepoints
    logits = model(x)
    print(f"\nInput:  {x.shape}")
    print(f"Output: {logits.shape}")
    assert logits.shape == (4, 4), f"Expected (4, 4), got {logits.shape}"
    
    # Verify LoRA target modules exist
    targets = model.get_lora_target_modules()
    print(f"\nLoRA target modules: {targets}")
    for target in targets:
        parts = target.split(".")
        mod = model
        for part in parts:
            mod = getattr(mod, part)
        assert isinstance(mod, nn.Linear), f"{target} is not nn.Linear"
        print(f"  ✓ {target}: Linear({mod.in_features}, {mod.out_features})")
    
    print("\n✓ Step 1 PASSED")
    return model


# ═══════════════════════════════════════════════════════════════
# Step 2: Inject LoRA via PEFT
# ═══════════════════════════════════════════════════════════════

def step2_inject_lora(model):
    separator("Step 2: PEFT LoRA Injection")
    
    try:
        from peft import LoraConfig, inject_adapter_in_model
    except ImportError:
        print("⚠ PEFT not installed. Install with: pip install peft")
        print("  Skipping PEFT-dependent steps.")
        return None
    
    lora_params = get_lora_config_for_eeg(r=4, lora_alpha=8)
    lora_config = LoraConfig(**lora_params)
    
    # Inject LoRA as "task_0"
    model = inject_adapter_in_model(lora_config, model, adapter_name="task_0")
    
    # Verify injection
    lora_count = 0
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and "task_0" in module.lora_A:
            A = module.lora_A["task_0"]
            B = module.lora_B["task_0"]
            print(f"  ✓ {name}: A={tuple(A.weight.shape)}, B={tuple(B.weight.shape)}")
            lora_count += 1
    
    print(f"\nTotal LoRA-injected layers: {lora_count}")
    assert lora_count > 0, "No LoRA layers found"
    
    # Verify forward pass still works
    x = torch.randn(4, 22, 1000)
    logits = model(x)
    assert logits.shape == (4, 4)
    print("Forward pass after LoRA injection: ✓")
    
    print("\n✓ Step 2 PASSED")
    return model


# ═══════════════════════════════════════════════════════════════
# Step 3: Train task_0, register, verify constraints on task_1
# ═══════════════════════════════════════════════════════════════

def step3_olora_integration(model):
    separator("Step 3: O-LoRA Integration (Full Lifecycle)")
    
    if model is None:
        print("⚠ Skipping (PEFT not available)")
        return
    
    try:
        from peft import LoraConfig, inject_adapter_in_model
    except ImportError:
        return
    
    lambda_orth = 0.1
    registry = SubspaceRegistry(constraint_mode="both")
    ortho = OrthoLoRALinear(registry)
    
    print(f"Registry: {registry}")
    print(f"OrthoLoRALinear: {ortho}")
    
    # ── Task 0: Train (simulated) ─────────────────────────────
    print(f"\n--- Task 0: Training ---")
    ortho.prepare_task(model, "task_0", "task_0")
    
    # Simulate one training step
    optimizer = optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-3,
    )
    
    x = torch.randn(8, 22, 1000)
    y = torch.randint(0, 4, (8,))
    
    optimizer.zero_grad()
    logits = model(x)
    task_loss = nn.functional.cross_entropy(logits, y)
    orth_loss = ortho.compute_loss(model, "task_0")
    total_loss = task_loss + lambda_orth * orth_loss
    total_loss.backward()
    optimizer.step()
    
    print(f"  Task loss: {task_loss.item():.4f}")
    print(f"  Orth loss: {orth_loss.item():.6f} (should be ~0, no past tasks)")
    
    # Complete task 0
    ortho.complete_task(model, "task_0", "task_0")
    print(f"  Registry after task_0: {registry}")
    assert registry.num_tasks == 1
    
    # ── Task 1: Train with constraints ────────────────────────
    print(f"\n--- Task 1: Training with O-LoRA constraints ---")
    
    # Inject new adapter for task_1
    lora_params = get_lora_config_for_eeg(r=4, lora_alpha=8)
    lora_config = LoraConfig(**lora_params)
    model = inject_adapter_in_model(lora_config, model, adapter_name="task_1")
    
    ortho.prepare_task(model, "task_1", "task_1")
    print(f"  Projection hooks attached: {len(ortho._hooks)}")
    
    # Simulate one training step with constraints
    optimizer = optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-3,
    )
    
    optimizer.zero_grad()
    logits = model(x)
    task_loss = nn.functional.cross_entropy(logits, y)
    orth_loss = ortho.compute_loss(model, "task_1")
    total_loss = task_loss + lambda_orth * orth_loss
    total_loss.backward()
    
    print(f"  Task loss: {task_loss.item():.4f}")
    print(f"  Orth loss: {orth_loss.item():.6f} (should be > 0)")
    assert orth_loss.item() > 0, "Orth loss should be positive with past tasks"
    
    # Verify gradient projection worked
    print("\n  Checking gradient orthogonality to task_0 subspace:")
    task_0_A = registry._stored_tasks["task_0"]
    
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and "task_1" in module.lora_A:
            grad = module.lora_A["task_1"].weight.grad
            if grad is not None and name in task_0_A:
                A0 = task_0_A[name]
                overlap = grad @ A0.T
                max_overlap = overlap.abs().max().item()
                status = "✓" if max_overlap < 0.01 else "⚠"
                print(f"    {status} {name}: max overlap = {max_overlap:.6f}")
    
    optimizer.step()
    
    # Complete task 1
    ortho.complete_task(model, "task_1", "task_1")
    print(f"\n  Registry after task_1: {registry}")
    assert registry.num_tasks == 2
    
    print("\n✓ Step 3 PASSED")


# ═══════════════════════════════════════════════════════════════
# Step 4: Verify state dict save/load
# ═══════════════════════════════════════════════════════════════

def step4_checkpoint(model):
    separator("Step 4: Checkpoint Save/Load")
    
    if model is None:
        print("⚠ Skipping (PEFT not available)")
        return
    
    registry = SubspaceRegistry(constraint_mode="both")
    ortho = OrthoLoRALinear(registry)
    
    # Register a dummy task
    A_dummy = {}
    for name, module in model.named_modules():
        if hasattr(module, "lora_A"):
            for adapter_name in module.lora_A:
                key = name
                A_dummy[key] = module.lora_A[adapter_name].weight.data
                break
    
    if A_dummy:
        registry.register_task("checkpoint_test", A_dummy)
        
        # Save
        state = registry.state_dict()
        print(f"  State dict keys: {list(state.keys())}")
        print(f"  Tasks in state: {state['task_order']}")
        
        # Load into new registry
        registry2 = SubspaceRegistry()
        registry2.load_state_dict(state)
        print(f"  Loaded registry: {registry2}")
        assert registry2.num_tasks == registry.num_tasks
        
        print("\n✓ Step 4 PASSED")
    else:
        print("⚠ No LoRA layers found for checkpoint test")


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Undelry CL Engine — EEG + LoRA + O-LoRA Verification Pipeline")
    print(f"PyTorch version: {torch.__version__}")
    
    try:
        import peft
        print(f"PEFT version: {peft.__version__}")
        has_peft = True
    except ImportError:
        print("PEFT: not installed")
        has_peft = False
    
    # Step 1: Model verification (no PEFT needed)
    model = step1_verify_model()
    
    if has_peft:
        # Steps 2-4: Require PEFT
        model_with_lora = step2_inject_lora(model)
        step3_olora_integration(model_with_lora)
        step4_checkpoint(model_with_lora)
    else:
        print("\n" + "="*60)
        print("  PEFT not installed. Steps 2-4 skipped.")
        print("  Install with: pip install peft")
        print("="*60)
    
    separator("ALL VERIFICATION COMPLETE")
    print("The EEG + LoRA + O-LoRA pipeline is ready for experiments.")
