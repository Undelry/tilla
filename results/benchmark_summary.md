# Benchmark Summary

## Cross-Subject Adaptation (9 subjects)

| Condition | Avg Accuracy | Avg Forgetting | BWT |
|-----------|-------------|----------------|-----|
| **O-LoRA** | 0.473 | **0.063** | -0.046 |
| Plain LoRA | 0.444 | 0.081 | -0.077 |
| Individual | 0.513 | 0.000 | 0.000 |
| Shared | 0.464 | 0.000 | 0.000 |

**O-LoRA reduces forgetting by 23%** vs Plain LoRA.

## Cross-Session Adaptation (9 subjects)

| Condition | Avg S1 Acc | Avg S2 Acc | Avg Forgetting |
|-----------|-----------|-----------|----------------|
| **O-LoRA** | 0.481 | 0.509 | **0.002** |
| Plain LoRA | 0.481 | 0.509 | 0.021 |
| Individual | 0.500 | 0.434 | 0.000 |
| Shared | 0.553 | 0.556 | 0.000 |

**O-LoRA reduces session forgetting by 89%** vs Plain LoRA.

## Key Findings

1. Orthogonal subspace constraints consistently reduce catastrophic forgetting
2. Cross-session: 4/9 subjects show positive transfer (negative forgetting) with O-LoRA
3. No accuracy trade-off: O-LoRA maintains or improves current-task performance

*Generated from results dated 20260227_093022 (cross-subject) and 20260227_102331 (cross-session).*
