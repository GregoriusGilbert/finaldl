"""Exact SHA-256 identity and a DCT perceptual hash. A close pHash is a review flag, not identity."""

import hashlib
from dataclasses import dataclass

import numpy as np
from PIL import Image

from foodguard.v2.collector.config import DEFAULT_PHASH_THRESHOLD


def sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _dct_1d(values: np.ndarray) -> np.ndarray:
    count = values.shape[0]
    result = np.zeros(count, dtype=np.float64)
    for frequency in range(count):
        total = 0.0
        for index in range(count):
            angle = np.pi * frequency * (2 * index + 1) / (2 * count)
            total += float(values[index]) * float(np.cos(angle))
        result[frequency] = total
    return result


def _dct_2d(block: np.ndarray) -> np.ndarray:
    row_transform = np.stack([_dct_1d(row) for row in block])
    return np.stack([_dct_1d(column) for column in row_transform.T]).T


def perceptual_hash(image: Image.Image, *, hash_size: int = 8, sample_size: int = 32) -> str:
    """64-bit DCT hash, returned as 16 hex characters. Equal hashes are not proof of identical files."""
    gray = image.convert("L").resize((sample_size, sample_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)
    frequencies = _dct_2d(pixels)
    low = frequencies[:hash_size, :hash_size]
    median = float(np.median(low))
    bits = low > median
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bool(bit))
    return f"{value:016x}"


def hamming_distance(left: str, right: str) -> int:
    if len(left) != len(right) or len(left) == 0:
        raise ValueError("Perceptual hashes must be non-empty and the same length.")
    return (int(left, 16) ^ int(right, 16)).bit_count()


@dataclass(frozen=True)
class NearDuplicateMatch:
    sample_id: str
    sha256: str
    distance: int


@dataclass
class DedupIndex:
    """Accepted hashes and perceptual hashes. Exact repeats are linked, not accepted again."""

    threshold: int = DEFAULT_PHASH_THRESHOLD
    sha_to_sample: dict[str, str] | None = None
    phash_to_samples: dict[str, list[tuple[str, str]]] | None = None

    def __post_init__(self) -> None:
        if self.sha_to_sample is None:
            self.sha_to_sample = {}
        if self.phash_to_samples is None:
            self.phash_to_samples = {}

    def exact_sample_id(self, digest: str) -> str | None:
        assert self.sha_to_sample is not None
        return self.sha_to_sample.get(digest)

    def nearest(self, phash: str) -> NearDuplicateMatch | None:
        assert self.phash_to_samples is not None
        best: NearDuplicateMatch | None = None
        for existing_hash, owners in self.phash_to_samples.items():
            distance = hamming_distance(phash, existing_hash)
            if distance > self.threshold:
                continue
            sample_id, digest = owners[0]
            if best is None or distance < best.distance:
                best = NearDuplicateMatch(sample_id=sample_id, sha256=digest, distance=distance)
        return best

    def remember(self, digest: str, phash: str, sample_id: str) -> None:
        assert self.sha_to_sample is not None
        assert self.phash_to_samples is not None
        self.sha_to_sample.setdefault(digest, sample_id)
        self.phash_to_samples.setdefault(phash, []).append((sample_id, digest))
