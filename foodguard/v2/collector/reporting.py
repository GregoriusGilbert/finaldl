"""Per-class target report. V1 files are not counted as acquired V2 images."""

from dataclasses import dataclass

from foodguard.v2.collector.config import TARGET_PER_CLASS
from foodguard.v2.collector.manifest import ManifestStore
from foodguard.v2.collector.registry import SourceRegistry, assess_source


@dataclass(frozen=True)
class ClassTargetRow:
    canonical_label: str
    target_count: int
    eligible_count: int
    rejected_count: int
    exact_duplicate_count: int
    near_duplicate_flagged_count: int
    remaining_target: int
    source_coverage: str
    license_eligibility: str
    completion_percent: float
    freshness_known_count: int
    freshness_unknown_count: int


def build_class_report(
    labels: tuple[str, ...],
    manifest: ManifestStore,
    registry: SourceRegistry,
    *,
    target: int = TARGET_PER_CLASS,
) -> list[ClassTargetRow]:
    rows: list[ClassTargetRow] = []
    for label in labels:
        related = [record for record in manifest.records if record.canonical_label == label]
        eligible = [record for record in related if record.eligible_for_target]
        rejected = [record for record in related if record.validation_status == "rejected"]
        duplicates = [record for record in related if record.validation_status == "duplicate_reference"]
        flagged = [record for record in related if record.validation_status == "flagged_near_duplicate"]
        sources = sorted({record.source_id for record in eligible})
        if not sources:
            license_state = "no_acquired_source"
        else:
            states = []
            for source_id in sources:
                decision = assess_source(registry.get(source_id))
                states.append("eligible" if decision.eligible else "blocked")
            license_state = ",".join(states)
        known_freshness = sum(record.freshness_label is not None for record in eligible)
        rows.append(
            ClassTargetRow(
                canonical_label=label,
                target_count=target,
                eligible_count=len(eligible),
                rejected_count=len(rejected),
                exact_duplicate_count=len(duplicates),
                near_duplicate_flagged_count=len(flagged),
                remaining_target=max(0, target - len(eligible)),
                source_coverage=",".join(sources),
                license_eligibility=license_state,
                completion_percent=round(100.0 * len(eligible) / target, 4) if target else 0.0,
                freshness_known_count=known_freshness,
                freshness_unknown_count=len(eligible) - known_freshness,
            )
        )
    return rows
