"""Audio loading and preprocessing (decode → mono → resample → normalize).

Public API:
    load_audio / load_audio_bytes / load_directory — produce AudioData
    to_mono, resample, normalize, scrub, high_pass_filter, preprocess
    synth — deterministic test-signal generators
"""

from .loader import (
    FFMPEG_SUFFIXES,
    SOUNDFILE_SUFFIXES,
    SUPPORTED_SUFFIXES,
    AudioData,
    AudioLoadError,
    ffmpeg_available,
    high_pass_filter,
    load_audio,
    load_audio_bytes,
    load_directory,
    normalize,
    preprocess,
    resample,
    scrub,
    to_mono,
)
from .loader import (
    AudioLoadError as LoadError,  # alias
)

__all__ = [
    "FFMPEG_SUFFIXES",
    "SOUNDFILE_SUFFIXES",
    "SUPPORTED_SUFFIXES",
    "AudioData",
    "AudioLoadError",
    "LoadError",
    "ffmpeg_available",
    "high_pass_filter",
    "load_audio",
    "load_audio_bytes",
    "load_directory",
    "normalize",
    "preprocess",
    "resample",
    "scrub",
    "to_mono",
]
