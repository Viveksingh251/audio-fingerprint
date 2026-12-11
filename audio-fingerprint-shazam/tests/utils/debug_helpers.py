"""Debug helpers: plotting, intermediate dumps and diagnostics.

Used by tests (auto-dump on failure) and by the ``debug`` CLI module.
Matplotlib is imported lazily so the suite still runs on headless CI boxes
without a display.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from afshazam.fingerprint.hashing import Hash
    from afshazam.fingerprint.peaks import Peak

DEFAULT_DUMP_DIR = Path("tests/.debug_dumps")


def _plt():
    import matplotlib

    matplotlib.use("Agg")  # headless-safe
    import matplotlib.pyplot as plt

    return plt


def plot_waveform_spectrogram_peaks(
    samples: np.ndarray,
    sample_rate: int,
    peaks: Sequence[Peak] | np.ndarray | None = None,
    *,
    n_fft: int = 4096,
    hop_length: int = 512,
    title: str = "waveform + spectrogram + peaks",
    save_path: str | Path | None = None,
    show: bool = False,
):
    """Three-panel figure: waveform, dB spectrogram, constellation overlay."""
    from afshazam.signal.spectrogram import compute_spectrogram

    result = compute_spectrogram(
        samples, sample_rate, n_fft=n_fft, window_size=n_fft,
        hop_length=hop_length, to_db=True,
    )
    s_db = result.values  # (n_frames, n_freq_bins)

    plt = _plt()
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)
    t = np.arange(samples.size) / sample_rate
    axes[0].plot(t, samples, lw=0.4)
    axes[0].set(title=title, xlabel="s", ylabel="amplitude")

    im = axes[1].imshow(
        s_db.T, origin="lower", aspect="auto", cmap="magma",
        extent=[result.times[0], result.times[-1],
                result.frequencies[0], result.frequencies[-1]],
    )
    axes[1].set(xlabel="time (s)", ylabel="freq (Hz)", title="spectrogram (dB)")
    fig.colorbar(im, ax=axes[1], label="dB")

    if peaks is not None:
        arr = _peaks_array(peaks)  # (N, 3): frame, freq_bin, amp
        if arr.size:
            axes[2].scatter(arr[:, 0] * hop_length / sample_rate,
                            arr[:, 1] * sample_rate / n_fft, s=4, c="cyan")
    axes[2].set(xlabel="time (s)", ylabel="freq (Hz)", title="constellation map")

    return _finish(fig, save_path, show)


def plot_constellation(
    peaks: Sequence[Peak] | np.ndarray,
    *,
    hop_seconds: float | None = None,
    hz_per_bin: float | None = None,
    title: str = "constellation map",
    save_path: str | Path | None = None,
    show: bool = False,
):
    """Standalone scatter of the constellation map (time x frequency)."""
    from afshazam.config import get_settings

    settings = get_settings()
    hop_seconds = hop_seconds if hop_seconds is not None else (
        settings.hop_length / settings.sample_rate)
    hz_per_bin = hz_per_bin if hz_per_bin is not None else (
        settings.sample_rate / settings.n_fft)

    arr = _peaks_array(peaks)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    if arr.size:
        sc = ax.scatter(arr[:, 0] * hop_seconds, arr[:, 1] * hz_per_bin,
                        c=arr[:, 2], s=6, cmap="viridis")
        fig.colorbar(sc, ax=ax, label="amplitude (dB)")
    ax.set(xlabel="time (s)", ylabel="freq (Hz)", title=title)
    return _finish(fig, save_path, show)


def plot_time_delta_histogram(
    query_hashes: Sequence[Hash],
    db_hits: dict[int, list[tuple[int, int]]],
    *,
    tolerance: int = 0,
    title: str = "time-delta histogram (query vs candidates)",
    save_path: str | Path | None = None,
    show: bool = False,
):
    """Histogram of ``Δt = db_offset - query_offset`` per candidate track.

    ``db_hits`` maps hash value -> ``[(track_id, db_offset), ...]`` as returned
    by ``FingerprintStore.lookup_hashes``. A true match shows one dominant,
    sharply-peaked bin.
    """
    from afshazam.matching.matcher import _build_hit_arrays, _score_time_deltas

    grouped: dict[int, list[int]] = {}
    for h in query_hashes:
        grouped.setdefault(int(h.value), []).append(int(h.anchor_frame))

    tids, dts = _build_hit_arrays(grouped, db_hits)
    win_tids, win_scores, win_dts = _score_time_deltas(tids, dts, tolerance)

    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    if tids.size:
        ax.hist(dts, bins=60, alpha=0.7, label="all hits")
    top = list(zip(win_tids.tolist(), win_scores.tolist(), win_dts.tolist()))[:5]
    legend = " | ".join(f"track {tid}: {score} votes @ Δt={dt}" for tid, score, dt in top)
    ax.set(xlabel="Δt (frames)", ylabel="count",
           title=f"{title}\ntop: {legend or 'no hits'}")
    return _finish(fig, save_path, show)


# ── Intermediate-result dumps ────────────────────────────────────────


def dump_pipeline_state(
    out_dir: str | Path = DEFAULT_DUMP_DIR,
    *,
    name: str = "run",
    samples: np.ndarray | None = None,
    sample_rate: int | None = None,
    s_db: np.ndarray | None = None,
    peaks: Sequence[Peak] | np.ndarray | None = None,
    hashes: Sequence[Hash] | None = None,
    extra: dict[str, object] | None = None,
) -> Path:
    """Persist every intermediate stage to ``out_dir`` for offline inspection.

    Writes ``<name>/{samples,spectrogram,peaks,hashes}.npy`` plus a small
    ``meta.json``. Returns the directory written.
    """
    out = Path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    meta: dict[str, object] = {"name": name}
    if samples is not None:
        np.save(out / "samples.npy", np.asarray(samples))
        meta["n_samples"] = int(np.asarray(samples).size)
    if sample_rate is not None:
        meta["sample_rate"] = int(sample_rate)
    if s_db is not None:
        np.save(out / "spectrogram.npy", np.asarray(s_db))
        meta["spectrogram_shape"] = list(np.asarray(s_db).shape)
    if peaks is not None:
        np.save(out / "peaks.npy", _peaks_array(peaks))
        meta["n_peaks"] = int(_peaks_array(peaks).shape[0])
    if hashes is not None:
        np.save(
            out / "hashes.npy",
            np.array([(h.value, h.anchor_frame) for h in hashes], dtype=np.int64),
        )
        meta["n_hashes"] = len(hashes)
    if extra:
        meta.update(extra)
    import json

    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return out


# ── Internals ────────────────────────────────────────────────────────


def _peaks_array(peaks: Sequence[Peak] | np.ndarray) -> np.ndarray:
    """Normalize Peak objects or (N, 3) arrays to an (N, 3) float array."""
    if isinstance(peaks, np.ndarray):
        if peaks.ndim == 2 and peaks.shape[1] >= 2:
            return peaks[:, :3].astype(np.float64)
        return np.empty((0, 3), dtype=np.float64)
    from afshazam.fingerprint.peaks import peaks_to_array

    return peaks_to_array(list(peaks))


def _finish(fig, save_path: str | Path | None, show: bool):
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120)
    if show:
        import matplotlib.pyplot as plt

        plt.show()
    else:
        import matplotlib.pyplot as plt

        plt.close(fig)
    return fig


__all__ = [
    "DEFAULT_DUMP_DIR",
    "dump_pipeline_state",
    "plot_constellation",
    "plot_time_delta_histogram",
    "plot_waveform_spectrogram_peaks",
]
