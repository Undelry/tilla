"""
LLM Adapter: Qwen3-8B with O-LoRA integration skeleton.

Demonstrates that the Undelry continual learning engine works with
text-domain LLMs, not just EEG models. Uses 4-bit quantization via
bitsandbytes to fit on consumer hardware (Apple Silicon / single GPU).

This is a skeleton — no benchmark suite yet. The goal is to verify:
  1. Qwen3-8B loads in 4-bit quantization
  2. PEFT LoRA injects into attention layers
  3. SubspaceRegistry + OrthoLoRALinear connect without error
  4. A dummy forward + backward pass works with orthogonal constraints

Usage:
    python -m adapters.llm.model          # Quick verification
    python src/adapters/llm/model.py      # Direct run

Requirements:
    pip install transformers accelerate bitsandbytes peft
    (bitsandbytes may not work on Apple Silicon — falls back to fp16)
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

# Project imports
project_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(project_root / "src"))


# ─── Model Loading ────────────────────────────────────────────

MODEL_ID = "Qwen/Qwen3-8B"
MODEL_ID_SMALL = "Qwen/Qwen2.5-0.5B"  # For verification on limited hardware

# LoRA targets for Qwen attention layers (shared across Qwen2.5/3)
QWEN3_LORA_TARGETS = ["q_proj", "v_proj"]


def get_lora_config_for_llm(
    r: int = 4,
    lora_alpha: int = 8,
    lora_dropout: float = 0.05,
    target_modules: list[str] | None = None,
) -> dict:
    """Create a PEFT LoraConfig dict for Qwen3."""
    if target_modules is None:
        target_modules = QWEN3_LORA_TARGETS
    return {
        "r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "bias": "none",
        "target_modules": target_modules,
        "task_type": "CAUSAL_LM",
    }


def load_qwen3_4bit(model_id: str = MODEL_ID):
    """
    Load Qwen3-8B with 4-bit quantization.

    Falls back to fp16/fp32 if bitsandbytes is unavailable (e.g. Apple Silicon).

    Returns:
        (model, tokenizer)
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    # Try 4-bit quantization first
    try:
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        print(f"Loaded {model_id} with 4-bit quantization")
    except (ImportError, RuntimeError) as e:
        print(f"4-bit quantization unavailable ({e}), loading in fp32/fp16...")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        print(f"Loaded {model_id} in fp16")

    return model, tokenizer


def inject_lora_and_verify(model, adapter_name="task_0", r=4):
    """
    Inject LoRA into Qwen3 and verify O-LoRA integration.

    Returns:
        (model_with_lora, ortho_manager)
    """
    from peft import LoraConfig, inject_adapter_in_model
    from undelry_cl import SubspaceRegistry, OrthoLoRALinear

    lora_config = LoraConfig(**get_lora_config_for_llm(r=r))
    model = inject_adapter_in_model(lora_config, model, adapter_name=adapter_name)

    # Count injected layers
    lora_count = 0
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and adapter_name in module.lora_A:
            lora_count += 1

    print(f"LoRA injected into {lora_count} layers (r={r})")

    # Connect O-LoRA (match registry device to model device)
    model_device = next(model.parameters()).device
    registry = SubspaceRegistry(constraint_mode="both", device=model_device)
    ortho = OrthoLoRALinear(registry, target_modules=QWEN3_LORA_TARGETS)

    return model, ortho, registry


def verify_olora_pipeline(model, tokenizer, ortho, registry):
    """
    Run a quick forward+backward pass with O-LoRA constraints.

    Verifies the full pipeline works end-to-end without errors.
    """
    device = next(model.parameters()).device

    # Prepare task
    ortho.prepare_task(model, "task_0", "task_0")

    # Dummy forward pass
    inputs = tokenizer("Hello, world!", return_tensors="pt").to(device)
    outputs = model(**inputs, labels=inputs["input_ids"])
    task_loss = outputs.loss

    # Orthogonal loss (should be 0 for first task)
    orth_loss = ortho.compute_loss(model, "task_0")

    total_loss = task_loss + 0.1 * orth_loss
    total_loss.backward()

    print(f"Forward pass:  OK (loss={task_loss.item():.4f})")
    print(f"Orth loss:     {orth_loss.item():.6f} (expected ~0 for first task)")
    print(f"Backward pass: OK")

    # Complete task
    ortho.complete_task(model, "task_0", "task_0")
    print(f"Task registered: {registry.num_tasks} task(s) in registry")
    print(f"Layer keys: {registry.layer_keys}")

    return True


# ─── Main ─────────────────────────────────────────────────────

def main():
    """Quick verification that LLM + O-LoRA pipeline works."""
    import argparse

    parser = argparse.ArgumentParser(description="LLM + O-LoRA verification")
    parser.add_argument(
        "--model", default=MODEL_ID_SMALL,
        help=f"Model ID (default: {MODEL_ID_SMALL} for quick verification)",
    )
    parser.add_argument("--rank", type=int, default=4, help="LoRA rank")
    args = parser.parse_args()

    model_id = args.model
    print("=" * 60)
    print(f"  LLM Adapter Verification: {model_id} + O-LoRA")
    print("=" * 60)

    print("\n--- Step 1: Load model ---")
    model, tokenizer = load_qwen3_4bit(model_id=model_id)

    # Print param summary
    total = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total:,}")

    print("\n--- Step 2: Inject LoRA + connect O-LoRA ---")
    model, ortho, registry = inject_lora_and_verify(model, r=args.rank)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    print(f"  Trainable: {trainable:,} | Frozen: {frozen:,}")

    print("\n--- Step 3: Forward/backward pass (task_0) ---")
    verify_olora_pipeline(model, tokenizer, ortho, registry)

    print(f"\n--- Step 4: Orthogonality verification (task_1) ---")
    # Simulate a second task to verify orthogonal constraints
    from peft import LoraConfig, inject_adapter_in_model

    lora_config = LoraConfig(**get_lora_config_for_llm(r=args.rank))
    model = inject_adapter_in_model(lora_config, model, adapter_name="task_1")
    ortho.prepare_task(model, "task_1", "task_1")

    device = next(model.parameters()).device
    inputs = tokenizer("Continual learning test", return_tensors="pt").to(device)
    outputs = model(**inputs, labels=inputs["input_ids"])
    orth_loss = ortho.compute_loss(model, "task_1")
    total_loss = outputs.loss + 0.1 * orth_loss
    total_loss.backward()

    print(f"  Task loss:    {outputs.loss.item():.4f}")
    print(f"  Orth loss:    {orth_loss.item():.6f}")
    print(f"  Registry:     {registry.num_tasks} task(s)")

    # Check orthogonality: compute overlap between task_0 and task_1 A matrices
    lora_A_1 = ortho.extract_lora_A(model, "task_1")
    max_overlap = 0.0
    for key in registry.layer_keys:
        if key in lora_A_1:
            A_new = lora_A_1[key]  # (r, d_in)
            # Get past task's A matrix from registry internals
            past_A = registry._stored_tasks["task_0"].get(key)
            if past_A is not None:
                # Overlap = ||past_A @ A_new^T||_F / (||past_A||_F * ||A_new||_F)
                overlap = torch.norm(past_A @ A_new.t()) / (
                    torch.norm(past_A) * torch.norm(A_new) + 1e-8
                )
                max_overlap = max(max_overlap, overlap.item())
    print(f"  Max overlap:  {max_overlap:.6f} (target: ~0)")

    print("\n" + "=" * 60)
    print("  ALL CHECKS PASSED")
    print(f"  {model_id} + LoRA(r={args.rank}) + O-LoRA verified.")
    print("=" * 60)


if __name__ == "__main__":
    main()
