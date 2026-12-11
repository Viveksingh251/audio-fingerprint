"""Audio loading, decoding and preprocessing.

This module is the single entry point for getting *any* audio into the
pipeline as a clean, canonical signal:

    any container (wav/mp3/flac/m4a/ogg...) ──▶ mono float32 @ target rate
                                               (optionally high-passed and
                                               peak-normalized)

Design rules:

* **Returns** — loaders return an :class:`AudioData` dataclass holding the
  1-D ``samples`` array and the effective ``sample_rate`` (plus metadata).
  It is tuple-unpackable (``samples, rate = load_audio(...)``) and
  array-like where convenient.
* **Stereo → mono** — channels are *averaged* (equal-power downmix), which
  preserves the perceived level of centered content; callers can opt out
  with ``mono=False`` or pick a single channel via ``channel=0``.
* **Format support** — ``soundfile`` (libsndfile) decodes wav/flac/aiff/
  ogg natively; anything else (mp3, m4a, wma, ...) transparently falls
  back to an ``ffmpeg`` subprocess if installed. Unsupported input raises
  a descriptive :class:`AudioLoadError`.
* **No fingerprinting logic lives here** — this module is trivially
  testable with synthetic tones (see ``afshazam.audio.synth``).
"""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from ..config import get_settings
from ..logging_setup import get_logger

logger = get_logger(__name__)


class AudioLoadError(Exception):
    """Raised when audio cannot be decoded, in any format."""


# Suffixes decoded natively by soundfile/libsndfile.
SOUNDFILE_SUFFIXES = {".wav", ".wave", ".flac", ".aiff", ".aif", ".ogg", ".opus"}

# Suffixes that require the ffmpeg fallback (libsndfile cannot decode them).
FFMPEG_SUFFIXES = {".mp3", ".m4a", ".aac", ".wma", ".mp4", ".webm", ".3gp", ".amr"}

SUPPORTED_SUFFIXES = SOUNDFILE_SUFFIXES | FFMPEG_SUFFIXES


def ffmpeg_available() -> bool:
    """True if an ``ffmpeg`` binary is on PATH (enables mp3/m4a support)."""
    return shutil.which("ffmpeg") is not None


@dataclass(frozen=True, slots=True)
class AudioData:
    """Canonical result of every loader: clean mono samples + rate.

    Attributes:
        samples: 1-D float32 array in ``[-1, 1]`` (NaN/Inf scrubbed).
        sample_rate: Effective sample rate of ``samples`` in Hz.
        source: Where the audio came from (path, "<bytes>", "<microphone>").
        channels: Number of channels in the *source* before downmixing.
    """

    samples: np.ndarray
    sample_rate: int
    source: str | None = None
    channels: int = 1
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def duration_seconds(self) -> float:
        """Duration of the clip in seconds."""
        return len(self.samples) / self.sample_rate if self.sample_rate else 0.0

    @property
    def is_empty(self) -> bool:
        """True if there are no samples."""
        return self.samples.size == 0

    def __iter__(self):
        """Tuple-style unpacking: ``samples, rate = audio``."""
        return iter((self.samples, self.sample_rate))


# ── Preprocessing primitives (each independently testable) ────────


def to_mono(data: np.ndarray) -> np.ndarray:
    """Downmix to mono.

    * ``(N,)`` input is returned unchanged (already mono).
    * ``(N, C)`` input is averaged across channels — the standard
      equal-power downmix that keeps centered content at full level
      (unlike taking just the left channel, which drops anti-phased or
      right-panned material entirely).

    Args:
        data: Array of shape ``(N,)`` or ``(N, C)``.

    Returns:
        1-D float32 array of length ``N``.
    """
    if data.ndim == 1:
        return data.astype(np.float32, copy=False)
    if data.ndim == 2:
        if data.shape[1] == 1:
            return data[:, 0].astype(np.float32, copy=False)
        return data.mean(axis=1).astype(np.float32)
    raise AudioLoadError(f"Expected 1-D or 2-D audio, got shape {data.shape}")


def resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Resample ``samples`` from ``source_rate`` to ``target_rate``.

    Uses polyphase filtering (``scipy.signal.resample_poly``), which is
    both fast and alias-free for rational ratios. Identical rates are a
    no-op returning the same buffer.

    Args:
        samples: 1-D input array.
        source_rate: Current sample rate (Hz).
        target_rate: Desired sample rate (Hz).

    Raises:
        ValueError: If either rate is not positive.
    """
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive.")
    if source_rate == target_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)

    from math import gcd

    g = gcd(int(source_rate), int(target_rate))
    up, down = target_rate // g, source_rate // g

    from scipy.signal import resample_poly

    out = resample_poly(samples, up, down)
    return out.astype(np.float32, copy=False)


def normalize(samples: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Scale samples so the maximum absolute value equals ``peak``.

    Normalization makes fingerprint hashes robust to recording gain:
    the dB-compressed spectrogram becomes level-invariant. Silence is
    returned untouched (no division by zero).

    Args:
        samples: Input array, any shape.
        peak: Target absolute peak in ``[0, 1]``.

    Returns:
        Float32 array scaled to the requested peak.
    """
    if samples.size == 0:
        return samples.astype(np.float32, copy=False)
    max_abs = float(np.max(np.abs(samples)))
    if max_abs == 0.0 or not np.isfinite(max_abs):
        return np.zeros_like(samples, dtype=np.float32)
    return (samples / max_abs * peak).astype(np.float32)


def scrub(samples: np.ndarray) -> np.ndarray:
    """Replace NaN/Inf with 0 and clip to [-1, 1] (guard against bad decoders)."""
    if samples.size == 0:
        return samples.astype(np.float32, copy=False)
    clean = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(clean, -1.0, 1.0).astype(np.float32, copy=False)


def high_pass_filter(samples: np.ndarray, sample_rate: int, cutoff_hz: float = 80.0,
                     order: int = 2) -> np.ndarray:
    """Remove DC offset and rumble below ``cutoff_hz``.

    A gentle 2nd-order Butterworth applied with zero-phase
    (``sosfiltfilt``: forward-backward, no phase distortion — important,
    since the fingerprint pipeline is phase-blind but peak *positions*
    are not). Use ``high_pass=False`` when loading to skip this.

    Args:
        samples: 1-D input array.
        sample_rate: Rate of ``samples``.
        cutoff_hz: High-pass corner frequency in Hz (default 80 Hz —
          below the useful fingerprint band, above DC/rumble).
        order: Filter order (2 → 12 dB/octave).

    Returns:
        Filtered float32 array, same length as the input.
    """
    if samples.size == 0 or cutoff_hz <= 0:
        return samples.astype(np.float32, copy=False)
    sos = butter(order, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
    out = sosfiltfilt(sos, samples)
    return out.astype(np.float32, copy=False)


def preprocess(samples: np.ndarray, source_rate: int, target_rate: int, *,
               mono: bool = True, high_pass: bool = False,
               do_normalize: bool = True) -> np.ndarray:
    """Full preprocessing chain: mono → scrub → high-pass → resample → normalize.

    Exposed as a public function so each step's *combination* can be
    tested independently of file I/O.

    Args:
        samples: Raw decoded audio, 1-D ``(N,)`` or 2-D ``(N, C)``.
        source_rate: Sample rate of the raw audio.
        target_rate: Desired output rate.
        mono: Downmix multi-channel input (default True).
        high_pass: Apply the DC/rumble filter (default False).
        do_normalize: Peak-normalize to 0.95 (default True).

    Returns:
        Clean 1-D float32 array at ``target_rate``.
    """
    if mono:
        samples = to_mono(samples)
    samples = scrub(samples)
    if high_pass:
        samples = high_pass_filter(samples, source_rate)
    if source_rate != target_rate:
        samples = resample(samples, source_rate, target_rate)
    if do_normalize:
        samples = normalize(samples)
    return samples


# ── Decoding (file paths and in-memory bytes) ─────────────────────


def _validate_target(sample_rate: int | None) -> int:
    settings = get_settings()
    rate = sample_rate or settings.sample_rate
    if rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {rate}")
    return int(rate)


def _decode_soundfile(source: str | bytes, source_label: str) -> tuple[np.ndarray, int, int, dict[str, str]]:
    """Decode via soundfile. Returns (data, rate, channels, metadata).

    ``source`` may be a path string or raw bytes. soundfile/libsndfile
    consumes file-like objects without rewinding, so for bytes each
    call gets a *fresh* BytesIO (info and read cannot share one).
    """
    try:
        if isinstance(source, bytes):
            info = sf.info(io.BytesIO(source))
            data, rate = sf.read(io.BytesIO(source), dtype="float32", always_2d=True)
        else:
            info = sf.info(source)
            data, rate = sf.read(source, dtype="float32", always_2d=True)
    except Exception as exc:
        raise AudioLoadError(f"soundfile could not decode {source_label}: {exc}") from exc

    metadata: dict[str, str] = {}
    if info is not None:
        metadata = {"format": info.format, "frames": str(info.frames)}
    channels = data.shape[1]
    return data, int(rate), channels, metadata


def _decode_with_ffmpeg(raw: bytes | None, path: Path | None, target_rate: int,
                        source: str) -> tuple[np.ndarray, int, int]:
    """Decode arbitrary containers by piping raw PCM out of ffmpeg.

    Args:
        raw: In-memory payload (mutually exclusive with ``path``).
        path: File to decode (mutually exclusive with ``raw``).
        target_rate: Output sample rate.
        source: Label for error messages.

    Returns:
        ``(mono_samples, target_rate, source_channels)``.
    """
    if not ffmpeg_available():
        msg = (
            f"Cannot decode {source}: format not supported by soundfile and "
            "ffmpeg was not found on PATH. Install ffmpeg or convert the file "
            "to wav/flac."
        )
        raise AudioLoadError(msg)

    cmd = [
        "ffmpeg", "-nostdin", "-loglevel", "error",
        "-i", str(path) if path else "pipe:0",
        "-map", "0:a:0",
        "-ac", "1",                       # downmix to mono in the decoder
        "-ar", str(target_rate),          # resample in the decoder
        "-f", "f32le", "-acodec", "pcm_f32le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            input=raw if raw is not None else None,
            capture_output=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioLoadError(f"ffmpeg timed out decoding {source}") from exc
    except OSError as exc:
        raise AudioLoadError(f"ffmpeg failed to start: {exc}") from exc

    if proc.returncode != 0 or not proc.stdout:
        stderr = proc.stderr.decode(errors="replace")[:300]
        raise AudioLoadError(f"ffmpeg could not decode {source}: {stderr}")

    samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    # ffmpeg already mono/resampled; channel count of the source is unknown
    # without a probe, so report 1 (the effective output).
    return samples, target_rate, 1


def _sniff_suffix(raw: bytes) -> str:
    """Guess a container suffix from magic bytes (for ffmpeg temp files)."""
    head = raw[:12]
    if head.startswith(b"ID3") or (len(raw) > 1 and raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0):
        return ".mp3"
    if head[4:8] == b"ftyp":
        return ".m4a"
    if head.startswith(b"RIFF"):
        return ".wav"
    if head.startswith(b"fLaC"):
        return ".flac"
    if head.startswith(b"OggS"):
        return ".ogg"
    if head.startswith(b"\x1aE\xdf\xa3"):
        return ".webm"
    return ".mp3"  # most common upload format if nothing matches


def load_audio(path: str | Path, sample_rate: int | None = None, *,
               mono: bool = True, high_pass: bool = False,
               do_normalize: bool = True) -> AudioData:
    """Load an audio file into the canonical mono float32 format.

    Args:
        path: Path to any supported audio file (wav, flac, aiff, ogg,
            opus natively; mp3, m4a, wma, mp4 via ffmpeg if installed).
        sample_rate: Target rate in Hz; defaults to ``settings.sample_rate``.
        mono: Downmix stereo to mono by averaging channels (default True).
            With ``mono=False`` a stereo file keeps shape ``(N, 2)`` —
            only valid for downstream code that handles 2-D input.
        high_pass: Apply the 80 Hz DC/rumble high-pass filter.
        do_normalize: Peak-normalize to 0.95.

    Returns:
        :class:`AudioData` — tuple-unpackable ``(samples, sample_rate)``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        AudioLoadError: If the format is unsupported or undecodable.
    """
    target_rate = _validate_target(sample_rate)
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise AudioLoadError(
            f"Unsupported audio format {suffix!r} for {path.name}. "
            f"Supported: {sorted(SUPPORTED_SUFFIXES)}"
        )

    if suffix in SOUNDFILE_SUFFIXES:
        data, source_rate, channels, metadata = _decode_soundfile(str(path), path.name)
        samples = preprocess(data, source_rate, target_rate,
                             mono=mono, high_pass=high_pass, do_normalize=do_normalize)
    else:
        samples, out_rate, channels = _decode_with_ffmpeg(None, path, target_rate, path.name)
        # ffmpeg already did mono/resample; apply optional post-filters only.
        if high_pass:
            samples = high_pass_filter(samples, out_rate)
        if do_normalize:
            samples = normalize(samples)

    effective_rate = target_rate if suffix in FFMPEG_SUFFIXES or mono else source_rate
    logger.debug("loaded audio", extra={
        "source": path.name, "samples": int(np.atleast_1d(samples).shape[0] if samples.ndim else 0),
        "rate": target_rate, "channels": channels,
    })
    return AudioData(
        samples=samples, sample_rate=effective_rate, source=str(path),
        channels=channels, metadata=metadata,
    )


def load_audio_bytes(raw: bytes, sample_rate: int | None = None, *, filename: str | None = None,
                     mono: bool = True, high_pass: bool = False,
                     do_normalize: bool = True) -> AudioData:
    """Decode audio from an in-memory payload (e.g. an API upload).

    Tries soundfile first (covers wav/flac/ogg directly from bytes);
    falls back to ffmpeg through a temp file — the suffix is sniffed
    from magic bytes, or taken from ``filename`` when provided.

    Args:
        raw: Raw bytes of any supported audio container.
        sample_rate: Target rate; defaults to ``settings.sample_rate``.
        filename: Optional original filename — used to pick the container
            type when magic-byte sniffing is ambiguous.
        mono: Downmix stereo to mono by averaging channels (default True).
        high_pass: Apply the 80 Hz DC/rumble filter.
        do_normalize: Peak-normalize to 0.95.

    Returns:
        :class:`AudioData` — tuple-unpackable ``(samples, sample_rate)``.

    Raises:
        AudioLoadError: If neither soundfile nor ffmpeg can decode it.
    """
    target_rate = _validate_target(sample_rate)
    if not raw:
        raise AudioLoadError("Empty audio payload.")

    source_label = filename or "<bytes>"

    # 1) Native soundfile path (in-memory, no temp files).
    if not filename or Path(filename).suffix.lower() in SOUNDFILE_SUFFIXES:
        try:
            data, source_rate, channels, metadata = _decode_soundfile(raw, source_label)
            samples = preprocess(data, source_rate, target_rate,
                                 mono=mono, high_pass=high_pass, do_normalize=do_normalize)
            return AudioData(samples=samples, sample_rate=target_rate,
                             source="<bytes>", channels=channels, metadata=metadata)
        except AudioLoadError:
            if filename and Path(filename).suffix.lower() in SOUNDFILE_SUFFIXES:
                raise  # caller asserted this is a soundfile format — do not mask errors

    # 2) ffmpeg fallback via a temp file with the sniffed suffix.
    suffix = Path(filename).suffix.lower() if filename and Path(filename).suffix in SUPPORTED_SUFFIXES \
        else _sniff_suffix(raw)
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)
    try:
        samples, out_rate, channels = _decode_with_ffmpeg(raw, None, target_rate, source_label)
        if high_pass:
            samples = high_pass_filter(samples, out_rate)
        if do_normalize:
            samples = normalize(samples)
        return AudioData(samples=samples, sample_rate=out_rate,
                         source="<bytes>", channels=channels)
    finally:
        tmp_path.unlink(missing_ok=True)


def load_directory(directory: str | Path, sample_rate: int | None = None, *,
                   recursive: bool = False, high_pass: bool = False,
                   do_normalize: bool = True) -> list[AudioData]:
    """Load every supported audio file under ``directory``.

    Args:
        directory: Folder to scan.
        sample_rate: Target rate (default: settings).
        recursive: Include subdirectories.
        high_pass / do_normalize: Passed through to :func:`load_audio`.

    Returns:
        List of :class:`AudioData`, sorted by filename.

    TODO: parallelize with a thread pool for large libraries.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    pattern = "**/*" if recursive else "*"
    results: list[AudioData] = []
    for item in sorted(directory.glob(pattern)):
        if item.is_file() and item.suffix.lower() in SUPPORTED_SUFFIXES:
            results.append(load_audio(item, sample_rate,
                                      high_pass=high_pass, do_normalize=do_normalize))
    return results
