"""Streamlit demo interface.

Run:
    streamlit run src/afshazam/demo/streamlit_app.py

Provides a drag-and-drop UI for indexing songs and recognizing snippets
(upload or microphone) against the configured fingerprint database, with
spectrogram + peak visualization of the query.
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import streamlit as st

from afshazam.config import get_settings
from afshazam.database.repository import FingerprintRepository
from afshazam.fingerprint.fingerprinter import fingerprint_samples
from afshazam.pipelines.index_pipeline import index_file
from afshazam.pipelines.recognize_pipeline import recognize_bytes
from afshazam.signal.spectrogram import compute_spectrogram

st.set_page_config(page_title="🎵 Shazam-ish", page_icon="🎵", layout="centered")
st.title("🎵 Audio Fingerprint — Music Recognition")

settings = get_settings()
repo = FingerprintRepository()

tab_index, tab_recognize, tab_explore = st.tabs(
    ["📥 Index", "🔍 Recognize", "📊 Explore"],
)

# ── Index tab ──────────────────────────────────────────────────
with tab_index:
    st.write("Upload audio files to add them to the fingerprint database.")
    uploads = st.file_uploader(
        "Songs to index",
        type=["wav", "flac", "aiff", "mp3", "ogg", "m4a"],
        accept_multiple_files=True,
    )
    if uploads and st.button("Index files", type="primary"):
        progress = st.progress(0.0, text="Indexing…")
        for i, upload in enumerate(uploads):
            with tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp) / upload.name
                target.write_bytes(upload.getvalue())
                try:
                    result = index_file(target, repo)
                    if result.ok:
                        st.success(f"✅ {upload.name} → track {result.track_id} "
                                   f"({result.n_hashes} hashes)")
                    else:
                        st.warning(f"⚠️ {upload.name}: {result.error}")
                except Exception as exc:  # noqa: BLE001 - demo surface
                    st.error(f"❌ {upload.name}: {exc}")
            progress.progress((i + 1) / len(uploads), text=f"{upload.name} done")

# ── Recognize tab ──────────────────────────────────────────────
with tab_recognize:
    st.write("Upload a short snippet (5–15 s works best) or record from your mic.")
    source = st.radio("Query source", ["Upload a clip", "Record from microphone"],
                      horizontal=True, label_visibility="collapsed")

    query_bytes: bytes | None = None
    query_name = "query.wav"

    if source == "Upload a clip":
        query = st.file_uploader("Query snippet", type=["wav", "flac", "mp3", "ogg"])
        if query is not None:
            query_bytes = query.getvalue()
            query_name = query.name
    else:
        seconds = st.slider("Recording length (s)", 3.0, 15.0, 6.0, 0.5)
        if st.button("🎙️ Record", type="primary"):
            try:
                from afshazam.audio.microphone import record

                with st.spinner(f"Recording {seconds:.0f}s — play some music!"):
                    samples = record(seconds, settings.sample_rate)
                if samples.size == 0:
                    st.warning("Recording was silent — nothing captured.")
                else:
                    buf = io.BytesIO()
                    sf.write(buf, samples, settings.sample_rate, format="WAV")
                    query_bytes = buf.getvalue()
                    st.audio(query_bytes, format="audio/wav")
            except ImportError as exc:
                st.error(f"Microphone recording unavailable: {exc}")
            except Exception as exc:  # noqa: BLE001 - demo surface
                st.error(f"Recording failed: {exc}")

    if query_bytes is not None:
        output = None
        with st.spinner("Fingerprinting & matching…"):
            try:
                output = recognize_bytes(query_bytes)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not decode audio: {exc}")

        if output is not None:
            if output.is_match:
                best = output.matches[0]
                st.success(f"🎶 **{best.title}**"
                           + (f" — {best.artist}" if best.artist else ""))
                col1, col2, col3 = st.columns(3)
                col1.metric("Confidence", f"{best.confidence:.0%}")
                col2.metric("Matched hashes", f"{output.matched_hashes:,}")
                col3.metric("Track offset", f"{best.offset_seconds:.1f}s")
            else:
                st.error("No confident match.")
                if output.matches:
                    near = output.matches[0]
                    st.caption(f"Closest candidate: {near.title} "
                               f"(confidence {near.confidence:.0%})")
            st.caption(f"{output.query_hashes:,} query hashes · "
                       f"{output.duration_seconds:.1f}s of audio · "
                       f"threshold {settings.match_min_confidence:.0%}")

            if len(output.matches) > 1:
                with st.expander("Runners-up"):
                    for m in output.matches[1:]:
                        st.write(f"- **{m.title}** — {m.confidence:.0%} "
                                 f"({m.aligned_hashes} aligned hashes)")

        # ── Visualization: spectrogram with detected peaks ──────
        with st.expander("Query spectrogram & peaks", expanded=False):
            try:
                import matplotlib.pyplot as plt

                from afshazam.audio.loader import load_audio_bytes
                from afshazam.signal.visualization import plot_spectrogram

                audio = load_audio_bytes(query_bytes, settings.sample_rate)
                fp = fingerprint_samples(audio.samples, audio.sample_rate)
                spec_result = compute_spectrogram(audio.samples, audio.sample_rate)
                fig, ax = plt.subplots(figsize=(9, 3.5))
                plot_spectrogram(spec_result, spec_result.times, spec_result.frequencies,
                                 ax=ax, title=f"Query: {query_name}", colorbar=False)
                if fp.peaks:
                    times_s = np.array([p.frame for p in fp.peaks]) / settings.frames_per_second
                    freqs_hz = np.array([p.freq_bin for p in fp.peaks]) * settings.hz_per_bin
                    ax.scatter(times_s, freqs_hz, s=14, c="cyan", marker="o",
                               edgecolors="white", linewidths=0.3,
                               label=f"{len(fp.peaks)} peaks")
                    ax.legend(loc="upper right", fontsize="small")
                st.pyplot(fig)
                plt.close(fig)
            except Exception as exc:  # noqa: BLE001 - demo surface
                st.info(f"Visualization unavailable: {exc}")

# ── Explore tab ────────────────────────────────────────────────
with tab_explore:
    st.write(f"Database: {repo.count_tracks()} tracks indexed "
             f"({settings.effective_database_url.split('://')[0]} backend).")
    for track in repo.list_tracks():
        n = repo.count_hashes_for_track(track.id)
        with st.expander(f"#{track.id} {track.title}"
                         + (f" — {track.artist}" if track.artist else "")):
            duration = (f"{track.duration_seconds:.1f}s"
                        if track.duration_seconds else "?")
            st.write(f"hashes: {n:,} · duration: {duration}")
            if st.button("Delete", key=f"del-{track.id}"):
                repo.delete_track(track.id)
                st.rerun()



