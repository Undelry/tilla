"""
CLI entry point for tilla.

Subcommands:
  tilla demo eeg   -- Run EEG motor imagery experiments
  tilla demo llm   -- Run LLM + O-LoRA verification
  tilla train      -- (future) Custom model continual learning
  tilla evaluate   -- (future) Checkpoint evaluation
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import click


def _find_project_root() -> Path:
    """Find project root by looking for experiments/ directory."""
    candidate = Path(__file__).resolve().parent.parent.parent
    if (candidate / "experiments").is_dir():
        return candidate
    cwd = Path.cwd()
    if (cwd / "experiments").is_dir():
        return cwd
    for parent in cwd.parents:
        if (parent / "experiments").is_dir():
            return parent
    raise click.ClickException(
        "Cannot find project root (no experiments/ directory found). "
        "Run this command from the tilla project directory."
    )


@click.group()
@click.version_option(package_name="tilla")
def main():
    """tilla: Continual Learning with Orthogonal Subspace Constraints."""


# ── demo group ─────────────────────────────────────────────────


@main.group()
def demo():
    """Run demonstration experiments."""


@demo.command()
@click.option(
    "--type", "exp_type",
    type=click.Choice(["cross-subject", "cross-session"]),
    default="cross-subject",
    show_default=True,
    help="Experiment type.",
)
@click.option("--epochs", type=int, default=None, help="Training epochs per task.")
@click.option("--pretrain-epochs", type=int, default=None, help="Pre-training epochs.")
@click.option("--lr", type=float, default=None, help="Learning rate (Individual/Shared).")
@click.option("--lora-lr", type=float, default=None, help="LoRA fine-tune learning rate.")
@click.option("--lora-rank", type=int, default=None, help="LoRA rank.")
@click.option("--lambda-orth", type=float, default=None, help="Orthogonal constraint weight.")
@click.option("--batch-size", type=int, default=None, help="Batch size.")
@click.option("--device", type=str, default=None, help="Device (cpu/cuda/mps).")
@click.option("--subjects", type=str, default=None, help="Subject IDs, comma-separated.")
@click.option(
    "--conditions", type=str, default=None,
    help="Conditions to run (olora,plain_lora,individual,shared).",
)
def eeg(exp_type, **kwargs):
    """Run EEG motor imagery experiments (BCI IV 2a)."""
    root = _find_project_root()

    script_map = {
        "cross-subject": root / "experiments" / "eeg_cross_subject.py",
        "cross-session": root / "experiments" / "eeg_cross_session.py",
    }
    script = script_map[exp_type]

    if not script.exists():
        raise click.ClickException(f"Experiment script not found: {script}")

    cmd = [sys.executable, str(script)]

    option_map = {
        "epochs": "--epochs",
        "pretrain_epochs": "--pretrain_epochs",
        "lr": "--lr",
        "lora_lr": "--lora_lr",
        "lora_rank": "--lora_rank",
        "lambda_orth": "--lambda_orth",
        "batch_size": "--batch_size",
        "device": "--device",
        "subjects": "--subjects",
        "conditions": "--conditions",
    }

    for key, flag in option_map.items():
        value = kwargs.get(key)
        if value is not None:
            cmd.extend([flag, str(value)])

    click.echo(f"Running: {exp_type} experiment")
    click.echo(f"Script:  {script.relative_to(root)}")
    result = subprocess.run(cmd, cwd=str(root))
    sys.exit(result.returncode)


@demo.command()
@click.option("--model", type=str, default=None, help="HuggingFace model ID.")
@click.option("--rank", type=int, default=None, help="LoRA rank.")
def llm(**kwargs):
    """Run LLM + O-LoRA verification (Qwen)."""
    root = _find_project_root()
    script = root / "src" / "adapters" / "llm" / "model.py"

    if not script.exists():
        raise click.ClickException(f"LLM script not found: {script}")

    cmd = [sys.executable, str(script)]
    if kwargs.get("model") is not None:
        cmd.extend(["--model", kwargs["model"]])
    if kwargs.get("rank") is not None:
        cmd.extend(["--rank", str(kwargs["rank"])])

    click.echo("Running: LLM + O-LoRA verification")
    result = subprocess.run(cmd, cwd=str(root))
    sys.exit(result.returncode)


# ── Future skeleton commands ───────────────────────────────────


@main.command()
def train():
    """(Future) Train a custom model with continual learning."""
    click.echo("The 'train' command is not yet implemented.")
    click.echo("Use the Python API directly:")
    click.echo("  from undelry_cl import AdapterManager")


@main.command()
def evaluate():
    """(Future) Evaluate a checkpoint for forgetting metrics."""
    click.echo("The 'evaluate' command is not yet implemented.")
    click.echo("Use the Python API directly:")
    click.echo("  from undelry_cl import ForgettingEvaluator")
