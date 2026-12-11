# Backbone Preparation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Keep the three FoodGuard backbones trainable on the audited Freshness44 label map without starting that training early.

**Architecture:** One shared trunk and task heads whose widths come from the audit. Custom CNN, ResNet18, and EfficientNet-B0 already exist in `foodguard/models.py`. Head counts are constructor arguments. The training entry point still defaults to the prototype class tuples, and the cosine schedule is not stepped.

**Tech Stack:** Python 3.12, PyTorch, torchvision, unittest.

**Spec:** `docs/EXPERIMENT_DESIGN.md`, `docs/MODEL_ARCHITECTURE.md`, `docs/EVALUATION_PROTOCOL.md`

## Global Constraints

- Do not start training, and do not download another dataset.
- Do not invent Freshness44 class names or image counts.
- Do not modify or delete the active virtual environment.
- Do not stop or restart the Streamlit process.
- Multi-task heads are used only when the audit shows both labels.
- The three runs share one split file.
- Commit only when the user explicitly asks.

## Review Focus

- A training run that still writes the eight prototype fruit names into `best.pt` after the audit has a different list.
- A run that enables the freshness head when the audit has no freshness label.
- A run that changes batch size or learning rate for only one backbone and still describes the comparison as matched.
- A report that copies unit-test scores into the model table.
- A cosine-annealing claim while `fit` never calls `scheduler.step()`.

---

### Task 1: Confirm the audited label map

**Files:**
- Modify: `docs/DATASET.md`
- Test: `tests/test_experiments.py`

**Interfaces:**
- Consumes: a finished Freshness44 audit report on disk.
- Produces: `label_map: list[str]` and `multi_task` of `enabled` or `disabled`, accepted only by `validate_proposal(..., audit_report=path)`.

- [ ] **Step 1: Write the failing test** that loads the audited names and expects `load_experiment` to reject them when no report path is passed.
- [ ] **Step 2: Run `python -m unittest tests.test_experiments -v` and confirm the rejection.**
- [ ] **Step 3: Point `audit_report` at the real audit file. Do not type class names that the audit does not list.**
- [ ] **Step 4: Re-run the test.**
- [ ] **Step 5: Commit only if the user asked.**

### Task 2: Size the heads from that map

**Files:**
- Modify: `foodguard/train.py` (the `build_model` call and the class names stored in the checkpoint)
- Test: `tests/test_models.py`

**Interfaces:**
- Consumes: `build_model(name, num_fruits=..., num_freshness=...) -> MultiTaskClassifier`
- Produces: logits shaped `(batch, num_fruits)` and, only when freshness is in scope, `(batch, num_freshness)`.

- [ ] **Step 1: Write a failing test** that builds each backbone with a class count other than 8 and 2 and checks the logit widths.
- [ ] **Step 2: Run that test.** The constructor already accepts the counts; the test should fail only if a caller hardcodes 8 and 2.
- [ ] **Step 3: Thread the audited lengths into `fit` and into the checkpoint payload. Omit the freshness head when `multi_task` is `disabled`.**
- [ ] **Step 4: Re-run `python -m unittest tests.test_models tests.test_experiments -v`.**
- [ ] **Step 5: Commit only if the user asked.**

### Task 3: Apply the shared schedule

**Files:**
- Modify: `foodguard/train.py`
- Test: a new test that steps a cosine schedule on a tiny module, not on Freshness44.

**Interfaces:**
- Consumes: `proposed_scheduler == "cosine_annealing"`, `T_max` = epoch budget, `eta_min` = learning rate / 100.
- Produces: a learning rate that changes across epochs and is written on each history row.

- [ ] **Step 1: Write a failing test** on a one-parameter tensor and `CosineAnnealingLR` with the rule above.
- [ ] **Step 2: Run it and confirm failure.**
- [ ] **Step 3: Step that scheduler once per epoch inside `fit`, for every backbone, using that backbone's own base learning rate.**
- [ ] **Step 4: Re-run the unit tests. Do not call `fit` on the dataset.**
- [ ] **Step 5: Commit only if the user asked.**

Gate 4 still has to be approved before Task 3 is followed by a real training run. Task 1 cannot start until the Freshness44 zip is complete and audited.
