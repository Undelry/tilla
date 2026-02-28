# tilla

**Continual Learning Engine with Orthogonal Subspace Constraints**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

## What is this?

**ローカルAIが使うほど賢くなる技術を、オープンソースで開発者に届ける。**

tilla is a modality-agnostic continual learning framework for **any PyTorch model with `nn.Linear` layers**. It implements O-LoRA (Orthogonal Low-Rank Adaptation) to add new tasks without forgetting previous ones.

Built on [PEFT](https://github.com/huggingface/peft) LoRA, tilla constrains each new task's adapter to an orthogonal subspace, preventing catastrophic forgetting while preserving plasticity. Your model keeps learning — without losing what it already knows.

Ships with working adapters for:
- **EEG** (BCI Competition IV 2a, 4-class motor imagery)
- **LLM** (Qwen2.5/3 with 4-bit quantization)

## Key Results

| Experiment | O-LoRA Forgetting | Plain LoRA Forgetting | Reduction |
|------------|-------------------|-----------------------|-----------|
| Cross-Subject (9 subjects) | 6.3% | 8.1% | **-23%** |
| Cross-Session (9 subjects) | 0.2% | 2.1% | **-89%** |

O-LoRA achieves this with **no accuracy trade-off** — it maintains or improves current-task performance compared to unconstrained LoRA.

<details>
<summary>Full benchmark tables</summary>

### Cross-Subject Adaptation

| Condition | Avg Accuracy | Avg Forgetting | BWT |
|-----------|-------------|----------------|-----|
| **O-LoRA** | 0.473 | **0.063** | -0.046 |
| Plain LoRA | 0.444 | 0.081 | -0.077 |
| Individual | 0.513 | 0.000 | 0.000 |
| Shared | 0.464 | 0.000 | 0.000 |

### Cross-Session Adaptation

| Condition | Avg S1 Acc | Avg S2 Acc | Avg Forgetting |
|-----------|-----------|-----------|----------------|
| **O-LoRA** | 0.481 | 0.509 | **0.002** |
| Plain LoRA | 0.481 | 0.509 | 0.021 |
| Individual | 0.500 | 0.434 | 0.000 |
| Shared | 0.553 | 0.556 | 0.000 |

</details>

## Quick Start

```bash
pip install tilla
```

```python
from undelry_cl import SubspaceRegistry, OrthoLoRALinear
from peft import LoraConfig, inject_adapter_in_model

# 1. Create continual learning engine
registry = SubspaceRegistry(constraint_mode="both")
ortho = OrthoLoRALinear(registry, target_modules=["q_proj", "v_proj"])

# 2. Inject LoRA into your model
lora_cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
model = inject_adapter_in_model(lora_cfg, model, adapter_name="task_0")

# 3. Train with orthogonal constraints
ortho.prepare_task(model, "task_0", "task_0")
for x, y in dataloader:
    loss = criterion(model(x), y) + 0.1 * ortho.compute_loss(model, "task_0")
    loss.backward()
    optimizer.step()
ortho.complete_task(model, "task_0", "task_0")
# Repeat for task_1, task_2, ... — past tasks are protected.
```

## Architecture

```
Layer 3: Application Adapters
  ├── EEG Adapter (EEGTransformer, BCIIV2aDataset)
  └── LLM Adapter (Qwen + 4-bit quantization)

Layer 2: Tilla CL Engine (modality-agnostic)
  ├── SubspaceRegistry      — stores past A matrices, computes orth loss & projection
  ├── OrthoLoRALinear        — task lifecycle (prepare → train → complete)
  ├── AdapterManager         — high-level sequential training orchestrator
  └── ForgettingEvaluator    — accuracy matrix, forgetting, backward transfer

Layer 1: PEFT LoRA
  └── inject_adapter_in_model, LoraConfig
```

The engine works with any `nn.Module` that has `nn.Linear` layers — EEG models, LLMs, vision transformers, etc.

## Demo

```bash
# EEG: Cross-subject experiment (9 subjects, 4 conditions)
tilla demo eeg --type cross-subject --epochs 30 --subjects 1,2,3,4,5,6,7,8,9

# EEG: Cross-session experiment
tilla demo eeg --type cross-session --epochs 30

# LLM: Verify O-LoRA works with Qwen
tilla demo llm --model Qwen/Qwen2.5-0.5B --rank 4
```

## Benchmarks

![Cross-Subject Accuracy](results/figures/cross_subject_accuracy.png)
![Cross-Subject Forgetting](results/figures/cross_subject_forgetting.png)
![Cross-Session Forgetting](results/figures/cross_session_forgetting.png)

See [results/experiment_report.md](results/experiment_report.md) for the full report including per-subject accuracy matrices and analysis.

## How It Works

O-LoRA (Wang et al., EMNLP 2023) prevents catastrophic forgetting by constraining each new task's LoRA adapter to operate in a subspace orthogonal to all past tasks:

1. **Train task *t***: Standard LoRA fine-tuning with an additional regularization loss `L_orth = ||A_past @ A_t^T||^2`
2. **Register**: Store task *t*'s A matrix in the SubspaceRegistry
3. **Project (optional)**: Apply gradient projection hooks that remove past-subspace components from gradients during training of task *t+1*
4. **Result**: Each task learns complementary features without overwriting past knowledge

Three constraint modes: `"regularization"` (soft penalty), `"projection"` (hard constraint), `"both"`.

## Project Structure

```
src/undelry_cl/          Core CL engine
  subspace_registry.py   Orthogonal subspace management
  ortho_lora_linear.py   LoRA task lifecycle
  adapter_manager.py     Sequential training orchestrator
  forgetting_evaluator.py  Forgetting metrics
  cli.py                 CLI entry point

src/adapters/            Domain-specific adapters
  eeg/                   EEG motor imagery (BCI IV 2a)
  llm/                   LLM (Qwen + O-LoRA)

experiments/             Experiment scripts
  eeg_cross_subject.py   9-subject sequential adaptation
  eeg_cross_session.py   Session T → E adaptation
```

## Citation

If you use tilla in your research, please cite:

```bibtex
@software{maekawa2026tilla,
  title={tilla: Continual Learning Engine with Orthogonal Subspace Constraints},
  author={Maekawa, Joe},
  year={2026},
  url={https://github.com/undelry/tilla}
}
```

This project builds on the O-LoRA method:

```bibtex
@inproceedings{wang2023olora,
  title={Orthogonal Subspace Learning for Language Model Continual Learning},
  author={Wang, Xiao and Chen, Tianze and Ge, Qiming and Xia, Han and Bao, Rong and Zheng, Rui and Zhang, Qi and Gui, Tao and Huang, Xuanjing},
  booktitle={Findings of EMNLP},
  year={2023}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE) for details.
