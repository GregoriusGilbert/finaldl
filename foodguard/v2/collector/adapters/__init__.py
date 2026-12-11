"""Dataset source adapters."""

from foodguard.v2.collector.adapters.base import AcquisitionNotAuthorized, SourceAdapter
from foodguard.v2.collector.adapters.external import ExternalSourceAdapter
from foodguard.v2.collector.adapters.local_files import LocalFileAdapter
from foodguard.v2.collector.adapters.synthetic import SyntheticSourceAdapter

__all__ = [
    "AcquisitionNotAuthorized",
    "ExternalSourceAdapter",
    "LocalFileAdapter",
    "SourceAdapter",
    "SyntheticSourceAdapter",
]
