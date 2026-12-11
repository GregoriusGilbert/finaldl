"""Source registry. Missing or unknown license evidence never becomes permission to acquire."""

from foodguard.v2.collector.config import UNKNOWN_LICENSE_IDS, VERIFICATION_STATUSES
from foodguard.v2.collector.models import SourceEligibility, SourceRecord


class RegistryError(ValueError):
    """A source record is internally inconsistent."""


def _blank(value: str) -> bool:
    return value.strip() == ""


def assess_source(record: SourceRecord) -> SourceEligibility:
    """Return whether this source may be acquired. Unknown flags are not treated as yes."""
    reasons: list[str] = []
    if record.verification_status not in VERIFICATION_STATUSES:
        reasons.append("verification_status_invalid")
    elif record.verification_status != "verified":
        reasons.append("not_verified")
    license_id = record.license_id.strip().lower()
    if license_id in UNKNOWN_LICENSE_IDS:
        reasons.append("license_unknown")
    if _blank(record.license_url):
        reasons.append("license_url_missing")
    if _blank(record.attribution):
        reasons.append("attribution_missing")
    if _blank(record.source_url):
        reasons.append("source_url_missing")
    if record.local_caching_allowed is not True:
        reasons.append("local_caching_not_allowed")
    if record.commercial_use_allowed is None:
        reasons.append("commercial_use_unknown")
    if record.derivatives_allowed is None:
        reasons.append("derivatives_unknown")
    if record.redistribution_allowed is None:
        reasons.append("redistribution_unknown")
    return SourceEligibility(eligible=not reasons, reasons=tuple(reasons))


def licenses_can_be_combined(records: list[SourceRecord]) -> tuple[bool, str]:
    """Refuse a joint redistributable set when licenses differ or any source is ineligible.

    CC BY and CC BY-SA are different license ids. They are not treated as interchangeable.
    """
    if not records:
        return False, "no_sources"
    for record in records:
        decision = assess_source(record)
        if not decision.eligible:
            return False, "source_not_eligible"
        if record.redistribution_allowed is not True:
            return False, "redistribution_not_allowed"
    license_ids = {record.license_id.strip() for record in records}
    if len(license_ids) != 1:
        return False, "mixed_licenses"
    return True, "single_verified_license"


class SourceRegistry:
    """In-memory registry. Persistence is the caller's manifest, not a hidden download."""

    def __init__(self) -> None:
        self._records: dict[str, SourceRecord] = {}

    def add(self, record: SourceRecord) -> SourceEligibility:
        if record.verification_status not in VERIFICATION_STATUSES:
            raise RegistryError(f"Unknown verification status '{record.verification_status}'.")
        if not record.source_id.strip():
            raise RegistryError("source_id is required.")
        self._records[record.source_id] = record
        return assess_source(record)

    def get(self, source_id: str) -> SourceRecord:
        try:
            return self._records[source_id]
        except KeyError as exc:
            raise RegistryError(f"Unknown source '{source_id}'.") from exc

    def eligibility(self, source_id: str) -> SourceEligibility:
        return assess_source(self.get(source_id))

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._records))
