# FoodGuard AI — Development Status

Checked: **2026-12-11** after Phase **15A** (technical QA).

## Dataset — Freshness44

Train **37,529** · validation **8,043** · test **8,040** (seed 42). Splits unchanged.

## Model selection (inference)

**EfficientNet-B0** — `outputs/experiments/efficientnet_b0/best.pt`  
Test mean macro F1 **0.9953** (Phase 14A). Other `best.pt` files unchanged.

## Phase 14B — Streamlit app

- Entry: `streamlit run app/streamlit_app.py` (from project root, with `.venv` active).
- Default checkpoint: EfficientNet-B0; 21 produce + Fresh/Rotten freshness.
- Preprocessing: `foodguard.preprocessing` (letterbox 224, no augmentation).
- Report: [`phase14b_application_integration.md`](../reports/experiments/phase14b_application_integration.md)

## Phase 14A

Test evaluation complete — [`phase14a_test_evaluation.md`](../reports/experiments/phase14a_test_evaluation.md)

## Phase 15A — Technical QA

- Reports: `reports/qa/phase15a_final_qa_report.md` and companion audits.
- CUDA/CPU test fix: `tests/test_training_pipeline.py` (batch moved to checkpoint load device).
- Checkpoint SHA-256 verified unchanged for all three `best.pt` files.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

**45/45 pass** on CUDA machine (2026-12-11). App tests: `tests/test_app_inference.py` (with real EfficientNet checkpoint).

## Next

Await explicit approval for **Phase 15B**. No report/video/submission work until approved.

---

## V2 planning — Phase 16A (read-only audit)

**Date:** 2026-12-11  
**Scope:** Dataset, label mapping, model reuse, 50-class taxonomy **proposal**, data strategy, OOD requirements, storage estimates. **No V1 changes.**

| Deliverable | Path |
|-------------|------|
| Dataset & mapping audit | `reports/v2/phase16a_dataset_audit.md` |
| V1 label table (CSV) | `reports/v2/phase16a_existing_label_mapping.csv` |
| Proposed 50-class taxonomy | `reports/v2/phase16a_proposed_50_class_taxonomy.csv` |
| Data strategy | `reports/v2/phase16a_data_strategy.md` |
| Open-set requirements | `reports/v2/phase16a_open_set_data_requirements.md` |
| Storage / compute notes | `reports/v2/phase16a_storage_compute_estimates.md` |

**Confirmed:** V1 remains 21 produce + 2 freshness; Freshness44 **53,612** eligible; ImageNet EfficientNet-B0 weights **cached** at `~/.cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth`.

**Next (V2):** User review of taxonomy and data strategy → explicit approval before **Phase 16B** (no auto-start).

---

## V2 planning — Phase 16B (research and acquisition plan)

**Date:** 2026-12-11  
**Scope:** Naming cleanup, external source research, OOD plan, freshness gap, collector design, and target feasibility. **No downloads, embeddings, training, or V1 edits.**

| Deliverable | Path |
|-------------|------|
| Approved taxonomy | `reports/v2/phase16b_approved_taxonomy.csv` |
| Source catalog | `reports/v2/phase16b_dataset_source_catalog.csv` |
| Class-to-source matrix | `reports/v2/phase16b_class_source_matrix.csv` |
| OOD plan | `reports/v2/phase16b_ood_source_plan.md` |
| Freshness plan | `reports/v2/phase16b_freshness_source_plan.csv` |
| Collector design | `reports/v2/phase16b_acquisition_architecture.md` |
| Feasibility | `reports/v2/phase16b_data_feasibility_report.md` |
| Summary | `reports/v2/phase16b_research_summary.md` |

**Verified:** 50 classes renamed in a new CSV. 21 V1 classes stay. 46 classes have a verified candidate source. 0 classes have a measured path to 1,000 images that already pass decode, de-duplication, a 224-pixel side, and a license check. None of the 29 new classes has an explicit Fresh / Rotten source.

**Next:** Wait for approval before **Phase 17** (automated dataset collector). Do not start it automatically.

---

## V2 collector — Phase 17A (infrastructure only)

**Date:** 2026-12-11  
**Scope:** License-aware collector, image checks, SHA-256 and pHash, versioned manifest, resumable jobs, and class-target reporting. **No downloads, embeddings, training, or V1 edits.**

| Deliverable | Path |
|-------------|------|
| Architecture | `reports/v2/phase17a_collector_architecture.md` |
| Metadata schema | `reports/v2/phase17a_metadata_schema.md` |
| Tests | `reports/v2/phase17a_test_report.md` |
| Package | `foodguard/v2/collector/` |

**Verified:** `.venv/bin/python -m unittest discover -s tests -v` — exit 0, **67/67** (45 existing + 22 new). `data/v2/` was not created. Every class report is 0 acquired images.

**Next:** Wait for explicit approval before **Phase 17B**. Do not download or scrape.

---

## V2 pilot — Phase 17B (three classes only)

**Date:** 2026-12-11  
**Scope:** At most 100 accepted images each for Apple, Dragon Fruit, and Jackfruit. **No embeddings, training, or V1 edits.**

| Deliverable | Path |
|-------------|------|
| Source verification | `reports/v2/phase17b_source_verification.md` |
| Acquisition | `reports/v2/phase17b_pilot_acquisition_report.md` |
| Quality review | `reports/v2/phase17b_pilot_quality_report.md` |
| Class summary | `reports/v2/phase17b_pilot_class_summary.csv` |
| Manifest | `data/v2/manifests/phase17b_pilot.jsonl` |

**Verified:** Accepted images are Apple 100, Dragon Fruit 100, Jackfruit 100. Total 300. Manifest rows 315. `.venv/bin/python -m unittest discover -s tests -v` — exit 0, **69/69**, 4.243 s. Nine V1 baseline hashes were unchanged.

**Next:** Stop. Do not expand acquisition past these three classes until a later phase is explicitly approved. All 7 accepted Jackfruit files from 2023-05-01 were viewed. Three show no fruit (bark, an insect, and an orchard) and were left in the manifest for manual review.