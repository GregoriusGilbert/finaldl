# Class Imbalance Strategy — Freshness44

Counts use **eligible** images (53,612) from [`label_mapping.json`](label_mapping.json).

## Distributions

### Produce (canonical)

- Max: Pomegranate **7,527**  
- Min: Watermelon **201**  
- Ratio max/min ≈ **37.4×** (on merged produce totals; folder-level max/min ≈ 120× pre-merge)

### Freshness

| Label | Count | % |
|-------|------:|--:|
| Fresh | 28,109 | 52.4% |
| Rotten | 25,505 | 47.6% |

Mild imbalance; freshness accuracy alone is not sufficient.

### Joint cells

44 folder-level cells → 42 unique `(produce, freshness)` pairs after Grape merge (two freshness × one Grape). Smallest cell: `Watermelon_Fresh` **51** images.

---

## Options compared

| Approach | Pros | Cons |
|----------|------|------|
| **Inverse-frequency class weights** | Simple; no sampler change; preserves joint sampling | Rare classes still seen rarely each epoch |
| Effective-number weights | Softer on very large classes | Extra hyperparameter (β); needs justification |
| Weighted random sampling | Boosts rare presence per epoch | Distorts joint (produce, freshness) unless carefully multilabel |
| Focal loss | Handles hard examples | Extra γ; two tasks need separate tuning |

---

## Recommended default (Gate 4 / training phase)

**Produce head:** `CrossEntropyLoss(weight=w_produce)` with inverse frequency:

```text
w_produce[c] ∝ 1 / n_c ,  normalized so mean(w)=1
```

**Freshness head:** unweighted CE (classes nearly balanced) **or** same inverse-freq for symmetry:

```text
w_freshness[f] ∝ 1 / n_f , normalized
```

**Total loss:**

```text
L_total = λ_produce * CE_produce + λ_freshness * CE_freshness
```

**Initial λ:** `λ_produce = 1.0`, `λ_freshness = 1.0` (matches current `fruit_loss_weight` / `freshness_loss_weight` in `configs/shared.json`).

**Rationale:** Produce imbalance dominates (~37×); freshness is near balance. Inverse-frequency weights are standard, interpretable, and do not require changing the DataLoader. Focal loss is deferred unless val macro F1 plateaus with many zero per-class recalls.

**Weighted sampling:** Not recommended initially — would skew freshness marginals unless using a multilabel sampler; document if tried later.

---

## Evaluation (imbalance-aware)

Primary comparison metric for model selection (already in `foodguard.train`): **validation mean macro F1** = average of produce macro F1 and freshness macro F1.

Also report:

- Produce macro precision / recall / F1  
- Freshness macro precision / recall / F1  
- **Per-class** produce F1 (especially Watermelon, Pear, Papaya)  
- Confusion matrices (both tasks)

Do not use test metrics for weight or λ tuning.

---

## MTL balance tuning (if needed)

If freshness dominates gradients (unlikely), reduce `λ_freshness` or increase produce weights only after reviewing per-task validation loss curves. Changes must be recorded in experiment config, not ad hoc.