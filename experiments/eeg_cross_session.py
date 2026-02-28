#!/usr/bin/env python3
"""
eeg_cross_session.py — Cross-session adaptation experiment with BCI IV 2a.

Per subject: Train on Session 1 (T) → Adapt to Session 2 (E).

Compares 4 conditions:
  1. O-LoRA:     Pre-trained base + Session T LoRA → Session E LoRA + orthogonal constraints
  2. Plain LoRA: Pre-trained base + Session T LoRA → Session E LoRA, no constraints
  3. Individual:  Train on Session T only, evaluate on Session E (no adaptation)
  4. Shared:      Pool both sessions, single model

Pipeline for LoRA conditions:
  Phase 0: Pre-train base model on all subjects' T sessions (shared)
  Phase 1: Per-subject Session T LoRA fine-tune
  Phase 2: Per-subject Session E LoRA fine-tune (with/without orthogonal constraints)

Usage:
    cd ~/undelry-cl
    python experiments/eeg_cross_session.py --epochs 30 --subjects 1,2,3,4,5,6,7,8,9
"""

from __future__ import annotations

import sys
import copy
import argparse
import json
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, ConcatDataset

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from adapters.eeg.model import EEGTransformer, EEGTransformerConfig, get_lora_config_for_eeg
from adapters.eeg.dataset import BCIIV2aDataset
from undelry_cl import SubspaceRegistry, OrthoLoRALinear, ForgettingEvaluator

DATA_DIR = project_root / "data" / "bci_iv_2a" / "processed"
RESULTS_DIR = project_root / "results" / "cross_session"


def make_train_val_split(dataset, val_ratio=0.2, seed=42):
    n = len(dataset)
    n_val = int(n * val_ratio)
    gen = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n, generator=gen).tolist()
    return Subset(dataset, indices[:n - n_val]), Subset(dataset, indices[n - n_val:])


def evaluate(model, dataloader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            correct += (model(X).argmax(1) == y).sum().item()
            total += y.size(0)
    return correct / max(total, 1)


def train_epoch(model, dataloader, optimizer, criterion, device,
                ortho=None, adapter_name=None, lambda_orth=0.0):
    model.train()
    total_loss = 0.0
    n = 0
    for X, y in dataloader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        if ortho is not None and lambda_orth > 0 and adapter_name is not None:
            loss = loss + lambda_orth * ortho.compute_loss(model, adapter_name)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n += 1
    return total_loss / max(n, 1)


def _unfreeze_head(model):
    """Unfreeze classifier + final_norm alongside LoRA."""
    for p in model.classifier.parameters():
        p.requires_grad_(True)
    for p in model.final_norm.parameters():
        p.requires_grad_(True)


# ─── Pre-training ─────────────────────────────────────────────

def pretrain_base(all_T_datasets, val_loaders, subjects, epochs, device, batch_size):
    """Pre-train shared base on all subjects' T sessions."""
    print("\n" + "=" * 60)
    print("  Phase 0: Pre-training shared base model")
    print("=" * 60)

    combined = ConcatDataset(list(all_T_datasets.values()))
    loader = DataLoader(combined, batch_size=batch_size, shuffle=True)
    print(f"  Training data: {len(combined)} samples from {len(all_T_datasets)} subjects")

    model = EEGTransformer().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss()

    best_avg = 0.0
    best_state = None

    for ep in range(epochs):
        train_epoch(model, loader, optimizer, criterion, device)
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            accs = [evaluate(model, val_loaders[s], device) for s in subjects[:3]]
            avg = sum(accs) / len(accs)
            marker = ""
            if avg >= best_avg:
                best_avg = avg
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                marker = " *"
            print(f"  Epoch {ep+1}/{epochs}: avg={avg:.3f}{marker}")

    print(f"  Best pre-train avg: {best_avg:.3f}")
    return best_state


# ─── Condition 1: O-LoRA ──────────────────────────────────────

def run_olora_session(subj, s1_train, s1_val, s2_train, s2_val,
                      pretrained_state, epochs, lr, lora_rank, lambda_orth, device, batch_size):
    from peft import LoraConfig, inject_adapter_in_model

    model = EEGTransformer()
    model.load_state_dict(pretrained_state)
    model.to(device)

    registry = SubspaceRegistry(constraint_mode="both", device=str(device))
    ortho = OrthoLoRALinear(registry)

    s1_train_loader = DataLoader(s1_train, batch_size=batch_size, shuffle=True)
    s1_val_loader = DataLoader(s1_val, batch_size=batch_size)
    s2_train_loader = DataLoader(s2_train, batch_size=batch_size, shuffle=True)
    s2_val_loader = DataLoader(s2_val, batch_size=batch_size)
    criterion = nn.CrossEntropyLoss()

    # Session T
    lora_config = LoraConfig(**get_lora_config_for_eeg(r=lora_rank, lora_alpha=lora_rank * 2))
    model = inject_adapter_in_model(lora_config, model, adapter_name="session_T")
    _unfreeze_head(model)
    model.to(device)
    ortho.prepare_task(model, "session_T", "session_T")

    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best_s1 = 0.0
    best_state_s1 = None
    for ep in range(epochs):
        train_epoch(model, s1_train_loader, optimizer, criterion, device,
                    ortho=ortho, adapter_name="session_T", lambda_orth=lambda_orth)
        if (ep + 1) % max(1, epochs // 5) == 0 or ep == epochs - 1:
            acc = evaluate(model, s1_val_loader, device)
            if acc >= best_s1:
                best_s1 = acc
                best_state_s1 = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state_s1.items()})
    s1_acc = best_s1
    ortho.complete_task(model, "session_T", "session_T")

    # Session E
    lora_config = LoraConfig(**get_lora_config_for_eeg(r=lora_rank, lora_alpha=lora_rank * 2))
    model = inject_adapter_in_model(lora_config, model, adapter_name="session_E")
    _unfreeze_head(model)
    model.to(device)
    ortho.prepare_task(model, "session_E", "session_E")

    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best_s2 = 0.0
    best_state_s2 = None
    for ep in range(epochs):
        train_epoch(model, s2_train_loader, optimizer, criterion, device,
                    ortho=ortho, adapter_name="session_E", lambda_orth=lambda_orth)
        if (ep + 1) % max(1, epochs // 5) == 0 or ep == epochs - 1:
            acc = evaluate(model, s2_val_loader, device)
            if acc >= best_s2:
                best_s2 = acc
                best_state_s2 = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state_s2.items()})
    s2_acc = best_s2
    s1_after = evaluate(model, s1_val_loader, device)
    ortho.complete_task(model, "session_E", "session_E")

    return {"s1_acc": s1_acc, "s2_acc": s2_acc, "s1_after_s2": s1_after,
            "forgetting": s1_acc - s1_after}


# ──��� Condition 2: Plain LoRA ──────────────────────────────────

def run_plain_lora_session(subj, s1_train, s1_val, s2_train, s2_val,
                           pretrained_state, epochs, lr, lora_rank, device, batch_size):
    from peft import LoraConfig, inject_adapter_in_model

    model = EEGTransformer()
    model.load_state_dict(pretrained_state)
    model.to(device)

    registry = SubspaceRegistry(constraint_mode="regularization", device=str(device))
    ortho = OrthoLoRALinear(registry)

    s1_train_loader = DataLoader(s1_train, batch_size=batch_size, shuffle=True)
    s1_val_loader = DataLoader(s1_val, batch_size=batch_size)
    s2_train_loader = DataLoader(s2_train, batch_size=batch_size, shuffle=True)
    s2_val_loader = DataLoader(s2_val, batch_size=batch_size)
    criterion = nn.CrossEntropyLoss()

    # Session T
    lora_config = LoraConfig(**get_lora_config_for_eeg(r=lora_rank, lora_alpha=lora_rank * 2))
    model = inject_adapter_in_model(lora_config, model, adapter_name="session_T")
    _unfreeze_head(model)
    model.to(device)
    ortho.prepare_task(model, "session_T", "session_T")

    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best_s1 = 0.0
    best_state_s1 = None
    for ep in range(epochs):
        train_epoch(model, s1_train_loader, optimizer, criterion, device)
        if (ep + 1) % max(1, epochs // 5) == 0 or ep == epochs - 1:
            acc = evaluate(model, s1_val_loader, device)
            if acc >= best_s1:
                best_s1 = acc
                best_state_s1 = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state_s1.items()})
    s1_acc = best_s1
    ortho.complete_task(model, "session_T", "session_T")

    # Session E
    lora_config = LoraConfig(**get_lora_config_for_eeg(r=lora_rank, lora_alpha=lora_rank * 2))
    model = inject_adapter_in_model(lora_config, model, adapter_name="session_E")
    _unfreeze_head(model)
    model.to(device)
    ortho.prepare_task(model, "session_E", "session_E")

    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best_s2 = 0.0
    best_state_s2 = None
    for ep in range(epochs):
        train_epoch(model, s2_train_loader, optimizer, criterion, device)
        if (ep + 1) % max(1, epochs // 5) == 0 or ep == epochs - 1:
            acc = evaluate(model, s2_val_loader, device)
            if acc >= best_s2:
                best_s2 = acc
                best_state_s2 = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state_s2.items()})
    s2_acc = best_s2
    s1_after = evaluate(model, s1_val_loader, device)
    ortho.complete_task(model, "session_E", "session_E")

    return {"s1_acc": s1_acc, "s2_acc": s2_acc, "s1_after_s2": s1_after,
            "forgetting": s1_acc - s1_after}


# ─── Condition 3: Individual ──────────────────────────────────

def run_individual_session(subj, s1_train, s1_val, s2_val, epochs, lr, device, batch_size):
    """Train on Session T only with early stopping, evaluate on Session E."""
    model = EEGTransformer().to(device)
    s1_train_loader = DataLoader(s1_train, batch_size=batch_size, shuffle=True)
    s1_val_loader = DataLoader(s1_val, batch_size=batch_size)
    s2_val_loader = DataLoader(s2_val, batch_size=batch_size)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_s1 = 0.0
    best_state = None
    for ep in range(epochs):
        train_epoch(model, s1_train_loader, optimizer, criterion, device)
        if (ep + 1) % max(1, epochs // 5) == 0 or ep == epochs - 1:
            acc = evaluate(model, s1_val_loader, device)
            if acc >= best_s1:
                best_s1 = acc
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    s1_acc = best_s1
    s2_acc = evaluate(model, s2_val_loader, device)

    return {"s1_acc": s1_acc, "s2_acc": s2_acc, "s1_after_s2": s1_acc, "forgetting": 0.0}


# ─── Condition 4: Shared ──────────────────────────────────────

def run_shared_session(subj, s1_train, s1_val, s2_train, s2_val, epochs, lr, device, batch_size):
    """Train on both sessions jointly with early stopping."""
    model = EEGTransformer().to(device)
    combined = ConcatDataset([s1_train, s2_train])
    combined_loader = DataLoader(combined, batch_size=batch_size, shuffle=True)
    s1_val_loader = DataLoader(s1_val, batch_size=batch_size)
    s2_val_loader = DataLoader(s2_val, batch_size=batch_size)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_avg = 0.0
    best_state = None
    for ep in range(epochs):
        train_epoch(model, combined_loader, optimizer, criterion, device)
        if (ep + 1) % max(1, epochs // 5) == 0 or ep == epochs - 1:
            a1 = evaluate(model, s1_val_loader, device)
            a2 = evaluate(model, s2_val_loader, device)
            avg = (a1 + a2) / 2
            if avg >= best_avg:
                best_avg = avg
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    s1_acc = evaluate(model, s1_val_loader, device)
    s2_acc = evaluate(model, s2_val_loader, device)

    return {"s1_acc": s1_acc, "s2_acc": s2_acc, "s1_after_s2": s1_acc, "forgetting": 0.0}


# ─── Main ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Cross-session EEG adaptation experiment")
    parser.add_argument("--epochs", type=int, default=30, help="Per-session training epochs")
    parser.add_argument("--pretrain_epochs", type=int, default=20, help="Pre-training epochs")
    parser.add_argument("--lr", type=float, default=3e-3, help="LR for Individual/Shared")
    parser.add_argument("--lora_lr", type=float, default=1e-3, help="LR for LoRA fine-tune")
    parser.add_argument("--lora_rank", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lambda_orth", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--subjects", type=str, default="1,2,3,4,5,6,7,8,9")
    parser.add_argument("--conditions", type=str, default="olora,plain_lora,individual,shared")
    args = parser.parse_args()

    device = torch.device(args.device)
    subjects = [int(s) for s in args.subjects.split(",")]
    conditions = args.conditions.split(",")

    print("=" * 60)
    print("  Cross-Session EEG Adaptation Experiment")
    print("=" * 60)
    print(f"Subjects:    {subjects}")
    print(f"Conditions:  {conditions}")
    print(f"Epochs:      {args.epochs} (pretrain: {args.pretrain_epochs})")
    print(f"LR:          {args.lr} (LoRA: {args.lora_lr})")
    print(f"LoRA rank:   {args.lora_rank}")
    print(f"Lambda_orth: {args.lambda_orth}")
    print(f"Device:      {device}")

    # ── Pre-train base for LoRA conditions ─────────────────────
    pretrained_state = None
    if "olora" in conditions or "plain_lora" in conditions:
        # Load all subjects' T sessions for pre-training
        all_T_datasets = {}
        all_T_val_loaders = {}
        for s in range(1, 10):
            ds = BCIIV2aDataset(str(DATA_DIR), subject=s, session="T")
            train_set, val_set = make_train_val_split(ds, seed=42)
            all_T_datasets[s] = train_set
            all_T_val_loaders[s] = DataLoader(val_set, batch_size=args.batch_size)

        pretrained_state = pretrain_base(
            all_T_datasets, all_T_val_loaders, subjects[:3],
            args.pretrain_epochs, device, args.batch_size,
        )

    # ── Per-subject experiments ────────────────────────────────
    all_results = {c: {} for c in conditions}

    for subj in subjects:
        print(f"\n{'='*60}")
        print(f"  Subject {subj}")
        print(f"{'='*60}")

        s1_data = BCIIV2aDataset(str(DATA_DIR), subject=subj, session="T")
        s2_data = BCIIV2aDataset(str(DATA_DIR), subject=subj, session="E")

        s1_train, s1_val = make_train_val_split(s1_data, seed=42)
        s2_train, s2_val = make_train_val_split(s2_data, seed=42)
        print(f"  Session T: train={len(s1_train)}, val={len(s1_val)}")
        print(f"  Session E: train={len(s2_train)}, val={len(s2_val)}")

        if "olora" in conditions:
            print(f"\n  [O-LoRA]")
            res = run_olora_session(
                subj, s1_train, s1_val, s2_train, s2_val,
                pretrained_state, args.epochs, args.lora_lr,
                args.lora_rank, args.lambda_orth, device, args.batch_size,
            )
            all_results["olora"][subj] = res
            print(f"    S1={res['s1_acc']:.4f}, S2={res['s2_acc']:.4f}, "
                  f"S1_after={res['s1_after_s2']:.4f}, forg={res['forgetting']:.4f}")

        if "plain_lora" in conditions:
            print(f"\n  [Plain LoRA]")
            res = run_plain_lora_session(
                subj, s1_train, s1_val, s2_train, s2_val,
                pretrained_state, args.epochs, args.lora_lr,
                args.lora_rank, device, args.batch_size,
            )
            all_results["plain_lora"][subj] = res
            print(f"    S1={res['s1_acc']:.4f}, S2={res['s2_acc']:.4f}, "
                  f"S1_after={res['s1_after_s2']:.4f}, forg={res['forgetting']:.4f}")

        if "individual" in conditions:
            print(f"\n  [Individual]")
            res = run_individual_session(
                subj, s1_train, s1_val, s2_val,
                args.epochs, args.lr, device, args.batch_size,
            )
            all_results["individual"][subj] = res
            print(f"    S1={res['s1_acc']:.4f}, S2={res['s2_acc']:.4f}")

        if "shared" in conditions:
            print(f"\n  [Shared]")
            res = run_shared_session(
                subj, s1_train, s1_val, s2_train, s2_val,
                args.epochs, args.lr, device, args.batch_size,
            )
            all_results["shared"][subj] = res
            print(f"    S1={res['s1_acc']:.4f}, S2={res['s2_acc']:.4f}")

    # ── Summary ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)

    condition_names = {"olora": "O-LoRA", "plain_lora": "Plain LoRA",
                       "individual": "Individual", "shared": "Shared"}

    print(f"\n{'Condition':<15} {'Avg S1':>8} {'Avg S2':>8} {'Avg Forg':>10}")
    print("-" * 45)
    for cond in conditions:
        if not all_results[cond]:
            continue
        s1_avg = sum(r["s1_acc"] for r in all_results[cond].values()) / len(all_results[cond])
        s2_avg = sum(r["s2_acc"] for r in all_results[cond].values()) / len(all_results[cond])
        forg_avg = sum(r["forgetting"] for r in all_results[cond].values()) / len(all_results[cond])
        name = condition_names.get(cond, cond)
        print(f"{name:<15} {s1_avg:>8.4f} {s2_avg:>8.4f} {forg_avg:>10.4f}")

    print(f"\nPer-subject Session 2 accuracy:")
    header = f"{'Condition':<15}" + "".join(f"  S{s:02d}" for s in subjects)
    print(header)
    print("-" * len(header))
    for cond in conditions:
        if not all_results[cond]:
            continue
        name = condition_names.get(cond, cond)
        vals = "".join(
            f"{all_results[cond].get(s, {}).get('s2_acc', 0):>6.3f}" for s in subjects
        )
        print(f"{name:<15}{vals}")

    print(f"\nPer-subject forgetting (S1 acc drop after S2 adaptation):")
    header = f"{'Condition':<15}" + "".join(f"  S{s:02d}" for s in subjects)
    print(header)
    print("-" * len(header))
    for cond in ["olora", "plain_lora"]:
        if cond not in conditions or not all_results[cond]:
            continue
        name = condition_names.get(cond, cond)
        vals = "".join(
            f"{all_results[cond].get(s, {}).get('forgetting', 0):>6.3f}" for s in subjects
        )
        print(f"{name:<15}{vals}")

    # ── Save ───────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = RESULTS_DIR / f"results_{timestamp}.json"

    json_results = {}
    for cond, subj_dict in all_results.items():
        json_results[cond] = {str(k): v for k, v in subj_dict.items()}

    save_data = {
        "config": {
            "subjects": subjects,
            "epochs": args.epochs,
            "pretrain_epochs": args.pretrain_epochs,
            "lr": args.lr,
            "lora_lr": args.lora_lr,
            "lora_rank": args.lora_rank,
            "lambda_orth": args.lambda_orth,
            "batch_size": args.batch_size,
            "device": str(device),
        },
        "results": json_results,
        "timestamp": timestamp,
    }
    with open(result_file, "w") as f:
        json.dump(save_data, f, indent=2, default=str)
    print(f"\nResults saved to: {result_file}")


if __name__ == "__main__":
    main()
