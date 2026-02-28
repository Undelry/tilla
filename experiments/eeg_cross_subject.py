#!/usr/bin/env python3
"""
eeg_cross_subject.py — Cross-subject adaptation experiment with BCI IV 2a.

Compares 4 conditions for sequential learning across subjects:
  1. O-LoRA:     Pre-trained base + per-subject LoRA + orthogonal constraints
  2. Plain LoRA: Pre-trained base + per-subject LoRA, no constraints
  3. Individual:  Per-subject full fine-tune (independent models, upper bound)
  4. Shared:      Single model trained on all subjects jointly

Pipeline for LoRA conditions:
  Phase 1: Pre-train base model on all subjects' data (shared initialization)
  Phase 2: Sequential per-subject LoRA fine-tune (classifier head unfrozen)

Usage:
    cd ~/undelry-cl
    python experiments/eeg_cross_subject.py --epochs 50 --subjects 1,2,3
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
RESULTS_DIR = project_root / "results" / "cross_subject"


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


# ─── Pre-training ─────────────────────────────────────────────

def pretrain_base(all_train_datasets, val_loaders, subjects, epochs, device, batch_size):
    """Pre-train a shared base model on all subjects' data with early stopping."""
    print("\n" + "=" * 60)
    print("  Phase 0: Pre-training shared base model")
    print("=" * 60)

    combined = ConcatDataset(list(all_train_datasets.values()))
    loader = DataLoader(combined, batch_size=batch_size, shuffle=True)
    print(f"  Training data: {len(combined)} samples from {len(all_train_datasets)} subjects")

    model = EEGTransformer().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss()

    best_avg = 0.0
    best_state = None

    for ep in range(epochs):
        train_epoch(model, loader, optimizer, criterion, device)

        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            accs = {s: evaluate(model, val_loaders[s], device) for s in subjects}
            avg = sum(accs.values()) / len(accs)
            detail = ", ".join(f"S{s:02d}={accs[s]:.3f}" for s in subjects)
            marker = " *" if avg >= best_avg else ""
            print(f"  Epoch {ep+1}/{epochs}: avg={avg:.3f} ({detail}){marker}")
            if avg >= best_avg:
                best_avg = avg
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    print(f"  Best pre-train avg: {best_avg:.3f}")
    return best_state


def _unfreeze_head(model):
    """Unfreeze classifier head + final norm (always trainable alongside LoRA)."""
    for p in model.classifier.parameters():
        p.requires_grad_(True)
    for p in model.final_norm.parameters():
        p.requires_grad_(True)


# ─── Condition 1: O-LoRA ──────────────────────────────────────

def run_olora(subjects, train_loaders, val_loaders, pretrained_state,
              epochs, lr, lora_rank, lambda_orth, device, batch_size):
    from peft import LoraConfig, inject_adapter_in_model

    print("\n" + "=" * 60)
    print("  Condition: O-LoRA (orthogonal constraints)")
    print("=" * 60)

    model = EEGTransformer()
    model.load_state_dict(pretrained_state)
    model.to(device)

    registry = SubspaceRegistry(constraint_mode="both", device=str(device))
    ortho = OrthoLoRALinear(registry)
    evaluator = ForgettingEvaluator(device=str(device))

    for i, subj in enumerate(subjects):
        task_id = f"subject_{subj:02d}"
        print(f"\n--- Subject {subj} (task {i+1}/{len(subjects)}) ---")

        lora_config = LoraConfig(**get_lora_config_for_eeg(r=lora_rank, lora_alpha=lora_rank * 2))
        model = inject_adapter_in_model(lora_config, model, adapter_name=task_id)
        _unfreeze_head(model)
        model.to(device)

        ortho.prepare_task(model, task_id, task_id)

        trainable = [p for p in model.parameters() if p.requires_grad]
        n_trainable = sum(p.numel() for p in trainable)

        optimizer = optim.Adam(trainable, lr=lr)
        criterion = nn.CrossEntropyLoss()

        # Early stopping: track best state
        best_val = 0.0
        best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        for ep in range(epochs):
            loss = train_epoch(model, train_loaders[subj], optimizer, criterion, device,
                               ortho=ortho, adapter_name=task_id, lambda_orth=lambda_orth)
            if (ep + 1) % max(1, epochs // 5) == 0 or ep == epochs - 1:
                val_acc = evaluate(model, val_loaders[subj], device)
                marker = ""
                if val_acc >= best_val:
                    best_val = val_acc
                    best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    marker = " *"
                print(f"  Epoch {ep+1}/{epochs}: loss={loss:.4f}, val_acc={val_acc:.4f}{marker}")

        # Restore best
        model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
        print(f"  Best val: {best_val:.4f} (params={n_trainable})")

        ortho.complete_task(model, task_id, task_id)

        past_loaders = {f"subject_{s:02d}": val_loaders[s] for s in subjects[:i+1]}
        accs = evaluator.evaluate_all_past(model, past_loaders)
        print(f"  Past accs: " +
              ", ".join(f"S{s:02d}={accs.get(f'subject_{s:02d}', 0):.3f}" for s in subjects[:i+1]))

    return evaluator.compute_forgetting()


# ─── Condition 2: Plain LoRA ──────────────────────────────────

def run_plain_lora(subjects, train_loaders, val_loaders, pretrained_state,
                   epochs, lr, lora_rank, device, batch_size):
    from peft import LoraConfig, inject_adapter_in_model

    print("\n" + "=" * 60)
    print("  Condition: Plain LoRA (no constraints)")
    print("=" * 60)

    model = EEGTransformer()
    model.load_state_dict(pretrained_state)
    model.to(device)

    registry = SubspaceRegistry(constraint_mode="regularization", device=str(device))
    ortho = OrthoLoRALinear(registry)
    evaluator = ForgettingEvaluator(device=str(device))

    for i, subj in enumerate(subjects):
        task_id = f"subject_{subj:02d}"
        print(f"\n--- Subject {subj} (task {i+1}/{len(subjects)}) ---")

        lora_config = LoraConfig(**get_lora_config_for_eeg(r=lora_rank, lora_alpha=lora_rank * 2))
        model = inject_adapter_in_model(lora_config, model, adapter_name=task_id)
        _unfreeze_head(model)
        model.to(device)

        ortho.prepare_task(model, task_id, task_id)

        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.Adam(trainable, lr=lr)
        criterion = nn.CrossEntropyLoss()

        best_val = 0.0
        best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        for ep in range(epochs):
            loss = train_epoch(model, train_loaders[subj], optimizer, criterion, device)
            if (ep + 1) % max(1, epochs // 5) == 0 or ep == epochs - 1:
                val_acc = evaluate(model, val_loaders[subj], device)
                marker = ""
                if val_acc >= best_val:
                    best_val = val_acc
                    best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    marker = " *"
                print(f"  Epoch {ep+1}/{epochs}: loss={loss:.4f}, val_acc={val_acc:.4f}{marker}")

        model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
        print(f"  Best val: {best_val:.4f}")

        ortho.complete_task(model, task_id, task_id)

        past_loaders = {f"subject_{s:02d}": val_loaders[s] for s in subjects[:i+1]}
        accs = evaluator.evaluate_all_past(model, past_loaders)
        print(f"  Past accs: " +
              ", ".join(f"S{s:02d}={accs.get(f'subject_{s:02d}', 0):.3f}" for s in subjects[:i+1]))

    return evaluator.compute_forgetting()


# ─── Condition 3: Individual ──────────────────────────────────

def run_individual(subjects, train_loaders, val_loaders, epochs, lr, device, batch_size):
    print("\n" + "=" * 60)
    print("  Condition: Individual (per-subject fine-tune)")
    print("=" * 60)

    per_subject_acc = {}
    criterion = nn.CrossEntropyLoss()

    for subj in subjects:
        print(f"\n--- Subject {subj} ---")
        model = EEGTransformer().to(device)
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        best_val = 0.0
        best_state = None

        for ep in range(epochs):
            loss = train_epoch(model, train_loaders[subj], optimizer, criterion, device)
            if (ep + 1) % max(1, epochs // 5) == 0 or ep == epochs - 1:
                val_acc = evaluate(model, val_loaders[subj], device)
                marker = ""
                if val_acc >= best_val:
                    best_val = val_acc
                    best_state = copy.deepcopy(model.state_dict())
                    marker = " *"
                print(f"  Epoch {ep+1}/{epochs}: loss={loss:.4f}, val_acc={val_acc:.4f}{marker}")

        per_subject_acc[f"subject_{subj:02d}"] = best_val
        print(f"  Best accuracy: {best_val:.4f}")

    avg_acc = sum(per_subject_acc.values()) / len(per_subject_acc)
    return per_subject_acc, avg_acc


# ─── Condition 4: Shared ──────────────────────────────────────

def run_shared(subjects, train_loaders, val_loaders, all_train_datasets,
               epochs, lr, device, batch_size):
    print("\n" + "=" * 60)
    print("  Condition: Shared (all subjects, one model)")
    print("=" * 60)

    model = EEGTransformer().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    combined = ConcatDataset(list(all_train_datasets.values()))
    combined_loader = DataLoader(combined, batch_size=batch_size, shuffle=True)

    best_avg = 0.0
    best_state = None

    for ep in range(epochs):
        loss = train_epoch(model, combined_loader, optimizer, criterion, device)
        if (ep + 1) % max(1, epochs // 5) == 0 or ep == epochs - 1:
            accs = {f"subject_{s:02d}": evaluate(model, val_loaders[s], device) for s in subjects}
            avg = sum(accs.values()) / len(accs)
            marker = ""
            if avg >= best_avg:
                best_avg = avg
                best_state = copy.deepcopy(model.state_dict())
                marker = " *"
            print(f"  Epoch {ep+1}/{epochs}: loss={loss:.4f}, avg_val_acc={avg:.4f}{marker}")

    # Restore best and evaluate
    model.load_state_dict(best_state)
    per_subject_acc = {f"subject_{s:02d}": evaluate(model, val_loaders[s], device) for s in subjects}
    avg_acc = sum(per_subject_acc.values()) / len(per_subject_acc)
    return per_subject_acc, avg_acc


# ─── Main ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Cross-subject EEG adaptation experiment")
    parser.add_argument("--epochs", type=int, default=50, help="Per-task training epochs")
    parser.add_argument("--pretrain_epochs", type=int, default=20, help="Pre-training epochs")
    parser.add_argument("--lr", type=float, default=3e-3, help="LR for Individual/Shared")
    parser.add_argument("--lora_lr", type=float, default=1e-3, help="LR for LoRA fine-tune")
    parser.add_argument("--lora_rank", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lambda_orth", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--subjects", type=str, default="1,2,3,4,5,6,7,8,9")
    parser.add_argument("--pretrain_subjects", type=str, default=None,
                        help="Subjects for pre-training (default: all 1-9)")
    parser.add_argument("--conditions", type=str, default="olora,plain_lora,individual,shared")
    args = parser.parse_args()

    device = torch.device(args.device)
    subjects = [int(s) for s in args.subjects.split(",")]
    pretrain_subjects = ([int(s) for s in args.pretrain_subjects.split(",")]
                         if args.pretrain_subjects else list(range(1, 10)))
    conditions = args.conditions.split(",")

    print("=" * 60)
    print("  Cross-Subject EEG Adaptation Experiment")
    print("=" * 60)
    print(f"Eval subjects:     {subjects}")
    print(f"Pretrain subjects: {pretrain_subjects}")
    print(f"Conditions:        {conditions}")
    print(f"Epochs:            {args.epochs} (pretrain: {args.pretrain_epochs})")
    print(f"LR:                {args.lr} (LoRA: {args.lora_lr})")
    print(f"LoRA rank:         {args.lora_rank}")
    print(f"Lambda_orth:       {args.lambda_orth}")
    print(f"Device:            {device}")

    # ── Load data ──────────────────────────────────────────────
    print("\nLoading data...")
    train_loaders = {}
    val_loaders = {}
    train_datasets = {}
    all_train_datasets = {}

    all_subjects = sorted(set(subjects + pretrain_subjects))
    for subj in all_subjects:
        dataset = BCIIV2aDataset(str(DATA_DIR), subject=subj, session="T")
        train_set, val_set = make_train_val_split(dataset)
        train_datasets[subj] = train_set
        train_loaders[subj] = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
        val_loaders[subj] = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
        if subj in pretrain_subjects:
            all_train_datasets[subj] = train_set
        if subj in subjects:
            print(f"  Subject {subj}: train={len(train_set)}, val={len(val_set)}")

    # ── Pre-train base (for LoRA conditions) ───────────────────
    pretrained_state = None
    if "olora" in conditions or "plain_lora" in conditions:
        pretrained_state = pretrain_base(
            all_train_datasets, val_loaders, subjects,
            args.pretrain_epochs, device, args.batch_size,
        )

    # ── Run conditions ─────────────────────────────────────────
    all_results = {}

    if "olora" in conditions:
        metrics = run_olora(
            subjects, train_loaders, val_loaders, pretrained_state,
            args.epochs, args.lora_lr, args.lora_rank, args.lambda_orth,
            device, args.batch_size,
        )
        all_results["O-LoRA"] = {
            "avg_accuracy": metrics.avg_accuracy,
            "avg_forgetting": metrics.avg_forgetting,
            "backward_transfer": metrics.backward_transfer,
            "per_task_forgetting": metrics.per_task_forgetting,
            "acc_matrix": metrics.acc_matrix,
        }

    if "plain_lora" in conditions:
        metrics = run_plain_lora(
            subjects, train_loaders, val_loaders, pretrained_state,
            args.epochs, args.lora_lr, args.lora_rank,
            device, args.batch_size,
        )
        all_results["Plain LoRA"] = {
            "avg_accuracy": metrics.avg_accuracy,
            "avg_forgetting": metrics.avg_forgetting,
            "backward_transfer": metrics.backward_transfer,
            "per_task_forgetting": metrics.per_task_forgetting,
            "acc_matrix": metrics.acc_matrix,
        }

    if "individual" in conditions:
        accs, avg = run_individual(
            subjects, train_loaders, val_loaders,
            args.epochs, args.lr, device, args.batch_size,
        )
        all_results["Individual"] = {
            "avg_accuracy": avg,
            "avg_forgetting": 0.0,
            "backward_transfer": 0.0,
            "per_subject_accuracy": accs,
        }

    if "shared" in conditions:
        accs, avg = run_shared(
            subjects, train_loaders, val_loaders,
            {s: train_datasets[s] for s in subjects},
            args.epochs, args.lr, device, args.batch_size,
        )
        all_results["Shared"] = {
            "avg_accuracy": avg,
            "avg_forgetting": 0.0,
            "backward_transfer": 0.0,
            "per_subject_accuracy": accs,
        }

    # ── Summary ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    print(f"\n{'Condition':<15} {'Avg Acc':>10} {'Avg Forget':>12} {'BWT':>10}")
    print("-" * 50)
    for cond, res in all_results.items():
        print(f"{cond:<15} {res['avg_accuracy']:>10.4f} "
              f"{res['avg_forgetting']:>12.4f} "
              f"{res.get('backward_transfer', 0):>10.4f}")

    print(f"\nPer-subject accuracies (final):")
    header = f"{'Condition':<15}" + "".join(f"  S{s:02d}" for s in subjects)
    print(header)
    print("-" * len(header))

    for cond, res in all_results.items():
        if "acc_matrix" in res and res["acc_matrix"]:
            final_row = res["acc_matrix"][-1]
            vals = "".join(f"{v:>6.3f}" for v in final_row[:len(subjects)])
        elif "per_subject_accuracy" in res:
            vals = "".join(
                f"{res['per_subject_accuracy'].get(f'subject_{s:02d}', 0):>6.3f}"
                for s in subjects
            )
        else:
            vals = "  N/A"
        print(f"{cond:<15}{vals}")

    # ── Save ───────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = RESULTS_DIR / f"results_{timestamp}.json"

    save_data = {
        "config": {
            "subjects": subjects,
            "pretrain_subjects": pretrain_subjects,
            "epochs": args.epochs,
            "pretrain_epochs": args.pretrain_epochs,
            "lr": args.lr,
            "lora_lr": args.lora_lr,
            "lora_rank": args.lora_rank,
            "lambda_orth": args.lambda_orth,
            "batch_size": args.batch_size,
            "device": str(device),
        },
        "results": all_results,
        "timestamp": timestamp,
    }
    with open(result_file, "w") as f:
        json.dump(save_data, f, indent=2, default=str)
    print(f"\nResults saved to: {result_file}")


if __name__ == "__main__":
    main()
