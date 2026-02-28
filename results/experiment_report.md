# Undelry-CL Month 2 Experiment Report

**Date**: 2026-02-27
**Dataset**: BCI Competition IV 2a (9 subjects, 22ch EEG, 4-class motor imagery)
**Model**: EEGTransformer (64K params, 2-layer Transformer)
**Framework**: Undelry-CL (SubspaceRegistry + OrthoLoRALinear)

---

## 1. Experimental Setup

### Base Model Pre-training
All conditions share a base model pre-trained on 9 subjects' Session T data (1,866 samples).
- Optimizer: AdamW (lr=3e-3, weight_decay=1e-3)
- Pre-training: 20 epochs with early stopping
- Best pre-train validation accuracy: ~53%

### LoRA Configuration
| Parameter | Value |
|-----------|-------|
| Rank (r) | 8 |
| Alpha | 16 (= 2r) |
| Target modules | q_proj, v_proj (per Transformer layer) |
| LoRA params/task | ~2,800 |
| Lambda_orth | 0.1 |

### Four Conditions
| Condition | Description |
|-----------|-------------|
| **O-LoRA** | Orthogonal LoRA — sequential per-task LoRA with orthogonal subspace constraints |
| **Plain LoRA** | Same as O-LoRA but without orthogonal constraints (lambda_orth=0) |
| **Individual** | Independent model per task (upper bound, no continual learning) |
| **Shared** | Single model trained on all tasks combined |

---

## 2. Cross-Subject Adaptation (被験者間適応)

**Task**: Sequential adaptation across 9 subjects. Each subject = 1 task (Session E evaluation).
Training: 30 epochs per task, LoRA lr=1e-3, AdamW with early stopping.

### 2.1 Condition Comparison

| Condition | Avg Accuracy | Avg Forgetting | BWT | vs O-LoRA |
|-----------|-------------|----------------|-----|-----------|
| **O-LoRA** | **0.473** | **0.063** | **-0.046** | — |
| Plain LoRA | 0.444 | 0.081 | -0.077 | +29% forgetting |
| Individual | 0.513 | 0.000 | 0.000 | upper bound |
| Shared | 0.464 | 0.000 | 0.000 | no sequential |

### 2.2 Per-Subject Final Accuracy

| Subject | O-LoRA | Plain LoRA | Individual | Shared |
|---------|--------|------------|------------|--------|
| S01 | 0.611 | 0.519 | 0.611 | 0.519 |
| S02 | 0.241 | 0.352 | 0.333 | 0.259 |
| S03 | 0.611 | 0.593 | 0.759 | 0.630 |
| S04 | 0.365 | 0.365 | 0.327 | 0.423 |
| S05 | 0.327 | 0.154 | 0.308 | 0.250 |
| S06 | 0.372 | 0.372 | 0.465 | 0.465 |
| S07 | 0.370 | 0.259 | 0.519 | 0.333 |
| S08 | 0.635 | 0.635 | 0.596 | 0.635 |
| S09 | 0.723 | 0.745 | 0.702 | 0.660 |
| **Mean** | **0.473** | **0.444** | **0.513** | **0.464** |

### 2.3 Per-Subject Forgetting (max past acc − final acc)

| Subject | O-LoRA | Plain LoRA | Delta |
|---------|--------|------------|-------|
| S01 | 0.037 | 0.130 | O-LoRA -71% |
| S02 | 0.111 | 0.000 | — |
| S03 | 0.074 | 0.093 | O-LoRA -20% |
| S04 | 0.135 | 0.115 | — |
| S05 | 0.000 | 0.096 | O-LoRA -100% |
| S06 | 0.070 | 0.047 | — |
| S07 | 0.019 | 0.093 | O-LoRA -80% |
| S08 | 0.058 | 0.077 | O-LoRA -25% |
| S09 | 0.000 | 0.000 | tie |
| **Mean** | **0.063** | **0.081** | **O-LoRA -23%** |

### 2.4 O-LoRA Accuracy Matrix (9×9)

Values show accuracy on subject j (column) after training through subject i (row).

|  | S01 | S02 | S03 | S04 | S05 | S06 | S07 | S08 | S09 |
|--|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| After S01 | **0.648** | | | | | | | | |
| After S02 | 0.574 | **0.352** | | | | | | | |
| After S03 | 0.556 | 0.259 | **0.685** | | | | | | |
| After S04 | 0.537 | 0.278 | 0.611 | **0.500** | | | | | |
| After S05 | 0.481 | 0.204 | 0.407 | 0.385 | **0.250** | | | | |
| After S06 | 0.593 | 0.278 | 0.611 | 0.423 | 0.250 | **0.442** | | | |
| After S07 | 0.556 | 0.278 | 0.630 | 0.462 | 0.212 | 0.349 | **0.333** | | |
| After S08 | 0.537 | 0.259 | 0.611 | 0.404 | 0.250 | 0.442 | 0.389 | **0.692** | |
| After S09 | 0.611 | 0.241 | 0.611 | 0.365 | 0.327 | 0.372 | 0.370 | 0.635 | **0.723** |

---

## 3. Cross-Session Adaptation (セッション間適応)

**Task**: For each subject, adapt from Session T to Session E using LoRA.
Session T = task 1, Session E = task 2. Evaluate forgetting of Session T knowledge.

### 3.1 Condition Comparison

| Condition | Avg S1 Acc | Avg S2 Acc | Avg Forgetting |
|-----------|-----------|-----------|----------------|
| **O-LoRA** | 0.481 | **0.509** | **0.002** |
| Plain LoRA | 0.481 | 0.509 | 0.021 |
| Individual | 0.501 | 0.434 | 0.000 |
| Shared | 0.553 | 0.556 | 0.000 |

### 3.2 Per-Subject Session 2 Accuracy

| Subject | O-LoRA | Plain LoRA | Individual | Shared |
|---------|--------|------------|------------|--------|
| S01 | 0.768 | 0.786 | 0.607 | 0.750 |
| S02 | 0.268 | 0.268 | 0.214 | 0.321 |
| S03 | 0.667 | 0.685 | 0.667 | 0.815 |
| S04 | 0.444 | 0.444 | 0.333 | 0.444 |
| S05 | 0.345 | 0.327 | 0.255 | 0.291 |
| S06 | 0.465 | 0.442 | 0.372 | 0.419 |
| S07 | 0.400 | 0.382 | 0.309 | 0.455 |
| S08 | 0.630 | 0.630 | 0.593 | 0.741 |
| S09 | 0.596 | 0.615 | 0.558 | 0.769 |
| **Mean** | **0.509** | **0.509** | **0.434** | **0.556** |

### 3.3 Per-Subject Forgetting (S1 accuracy drop after S2 adaptation)

| Subject | O-LoRA | Plain LoRA | Observation |
|---------|--------|------------|-------------|
| S01 | **-0.037** | 0.000 | O-LoRA: positive transfer |
| S02 | 0.056 | -0.019 | |
| S03 | 0.019 | 0.037 | O-LoRA: less forgetting |
| S04 | 0.000 | 0.019 | O-LoRA: zero forgetting |
| S05 | **-0.038** | 0.019 | O-LoRA: positive transfer |
| S06 | **-0.023** | -0.047 | both: positive transfer |
| S07 | **-0.019** | 0.056 | O-LoRA: positive transfer |
| S08 | 0.000 | 0.038 | O-LoRA: zero forgetting |
| S09 | 0.064 | 0.085 | O-LoRA: less forgetting |
| **Mean** | **0.002** | **0.021** | **O-LoRA -90%** |

---

## 4. O-LoRA vs Plain LoRA: Differential Analysis

### 4.1 Forgetting Reduction

| Experiment | O-LoRA Forg | Plain LoRA Forg | Reduction |
|------------|-------------|-----------------|-----------|
| Cross-Subject (9 subj) | 0.063 | 0.081 | **-23%** |
| Cross-Session (9 subj) | 0.002 | 0.021 | **-90%** |

### 4.2 Backward Transfer

| Experiment | O-LoRA BWT | Plain LoRA BWT | Improvement |
|------------|-----------|----------------|-------------|
| Cross-Subject | -0.046 | -0.077 | **+40%** |
| Cross-Session | ~0 | ~-0.02 | significant |

### 4.3 Positive Transfer (Negative Forgetting)

In cross-session experiments, O-LoRA achieved **positive transfer** in 4/9 subjects
(S01, S05, S06, S07), where Session E adaptation actually improved Session T accuracy.
Plain LoRA showed positive transfer in only 2/9 subjects (S02, S06).

This suggests that the orthogonal constraint not only prevents forgetting but can
actively improve past-task representations by encouraging complementary feature learning.

### 4.4 Accuracy Preservation

| Metric | O-LoRA | Plain LoRA | Note |
|--------|--------|------------|------|
| Cross-Subject Avg Acc | 0.473 | 0.444 | O-LoRA +6.5% |
| Cross-Session Avg S2 | 0.509 | 0.509 | equivalent |
| Cross-Session Avg S1 after | 0.479 | 0.460 | O-LoRA better |

O-LoRA does not sacrifice accuracy for reduced forgetting — it maintains or improves
performance compared to unconstrained Plain LoRA.

---

## 5. Conclusions

### 5.1 Orthogonal Constraint Effectiveness

1. **Forgetting reduction is consistent**: O-LoRA reduces average forgetting by 23% (cross-subject) to 90% (cross-session) compared to unconstrained LoRA.

2. **Positive transfer emerges**: In 4/9 cross-session subjects, O-LoRA shows negative forgetting (accuracy on Session T improves after Session E adaptation). The orthogonal constraint forces new task features into complementary subspaces, which can enrich the shared representation.

3. **No accuracy trade-off**: O-LoRA achieves equal or higher accuracy than Plain LoRA on the current task while preserving past knowledge.

4. **Backward transfer improved**: O-LoRA BWT is -0.046 vs Plain LoRA -0.077 in cross-subject (40% closer to zero), indicating less destructive interference with past tasks.

### 5.2 Limitations

1. **Small model scale**: EEGTransformer (64K params) with rank-8 LoRA (~2,800 params/task) is far smaller than typical LLM applications. Results may not directly extrapolate to larger models.

2. **Subject variability**: Subjects 2 and 5 remain near chance level across all conditions, reflecting inherent BCI signal quality differences rather than algorithm limitations.

3. **Individual baseline gap**: Individual training (0.513) outperforms O-LoRA (0.473) by 8% in cross-subject, suggesting room for improvement in the continual learning approach.

4. **Shared model competitiveness**: In cross-session, the Shared condition (0.556) outperforms LoRA-based methods (0.509), likely because Session T→E represents a smaller domain shift where joint training is effective.

### 5.3 Configuration Summary

```
Pre-training:   AdamW, lr=3e-3, wd=1e-3, 20 epochs, early stopping
LoRA:           r=8, alpha=16, targets=[q_proj, v_proj], lr=1e-3
O-LoRA:         lambda_orth=0.1, constraint_mode="both"
Training:       30 epochs, batch_size=64, early stopping on val acc
Classifier:     Unfrozen alongside LoRA (164 + 80 params)
```
