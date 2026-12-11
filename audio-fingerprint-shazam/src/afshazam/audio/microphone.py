"""Microphone capture for real-time query recording.

Optional module — requires ``sounddevice`` (``pip install sounddevice``).
Used by the CLI ``afshazam listen`` command to record a short snippet and
hand it straight to the recognition pipeline.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..config import get_settings

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)


def record(seconds: float = 5.0, sample_rate: int | None = None) -> np.ndarray:
    """Record ``seconds`` of mono audio from the default input device.

    Args:
        seconds: Duration of the capture.
        sample_rate: Capture rate (default: ``settings.sample_rate``).

    Returns:
        1-D float32 array in [-1, 1].

    Raises:
        ImportError: If ``sounddevice`` is not installed.
        RuntimeError: If no microphone is available.

    TODO: support a device index argument and a stop-callback for
    streaming recognition.
    """
    import numpy as np  # runtime dependency for type-checking callers

    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:  # pragma: no cover - environment-dependent
        msg = "sounddevice is required for microphone recording: pip install sounddevice"
        raise ImportError(msg) from exc

    settings = get_settings()
    rate = sample_rate or settings.sample_rate

    recording = sd.rec(
        int(seconds * rate),
        samplerate=rate,
        channels=1,
        dtype="float32",
        blocking=True,
    )
    sd.wait()
    audio = recording[:, 0]

    # Trim leading/trailing silence so the fingerprint isn't diluted.
    audio = trim_silence(audio, rate)
    logger.debug("Captured %.1fs of audio (%d samples @ %d Hz)", seconds, len(audio), rate)
    return np.ascontiguousarray(audio, dtype=np.float32)


def trim_silence(samples: np.ndarray, sample_rate: int, threshold_db: float = -45.0) -> np.ndarray:
    """Trim leading and trailing portions below ``threshold_db``."""
    import numpy as np

    if samples.size == 0:
        return samples
    magnitude = np.abs(samples)
    threshold = np.max(magnitude) * (10 ** (threshold_db / 20)) if magnitude.max() > 0 else 0.0
    loud = np.where(magnitude > threshold)[0]
    if loud.size == 0:
        return samples
    # Keep a 50 ms margin around the detected speech/music region.
    margin = int(0.05 * sample_rate)
    return samples[max(loud[0] - margin, 0): min(loud[-1] + margin, len(samples))]
