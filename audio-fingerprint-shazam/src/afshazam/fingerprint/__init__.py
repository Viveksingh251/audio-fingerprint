"""Fingerprinting: peak finding, combinatorial hashing, end-to-end fingerprinter."""

from __future__ import annotations

from .fingerprinter import FingerprintResult, fingerprint_file, fingerprint_samples
from .hashing import (
    DT_BITS,
    F1_BITS,
    F2_BITS,
    FingerprintMode,
    Hash,
    generate_fingerprints,
    generate_hashes,
    hashes_from_spectrogram,
    pack_hash,
    unpack_all,
    unpack_hash,
)
from .peaks import (
    Peak,
    ThresholdMode,
    constellation_map,
    find_peaks,
    peaks_to_array,
    peaks_to_matrix,
)

__all__ = [
    "DT_BITS",
    "F1_BITS",
    "F2_BITS",
    "FingerprintMode",
    "FingerprintResult",
    "Hash",
    "Peak",
    "ThresholdMode",
    "constellation_map",
    "find_peaks",
    "fingerprint_file",
    "fingerprint_samples",
    "generate_fingerprints",
    "generate_hashes",
    "hashes_from_spectrogram",
    "pack_hash",
    "peaks_to_array",
    "peaks_to_matrix",
    "unpack_all",
    "unpack_hash",
]
