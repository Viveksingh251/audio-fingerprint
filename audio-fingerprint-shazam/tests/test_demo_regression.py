"""Regression tests driven by the demo package's known answers.

Generates the demo library + queries into a temp dir (deterministic seeds,
no network), indexes them, and asserts every query in
``examples/make_demo_package.py`` resolves to its expected song.

These are the "known answers" tests: any change that degrades recognition
accuracy — DSP parameter tweaks, peak/hashing regressions, matcher bugs —
breaks them loudly. Run the whole file after touching the fingerprint or
matching stages.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from afshazam.audio.synth import write_wav
from afshazam.config import get_settings
from afshazam.database.repository import FingerprintRepository
from afshazam.matching import Matcher
from afshazam.pipelines.index_pipeline import index_directory
from afshazam.pipelines.recognize_pipeline import recognize_file

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(_EXAMPLES))

from demo_songs import render_catalog


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """Render + index the demo catalog once for this module; yield queries."""
    schedule = importlib_util_load("make_demo_package").QUERY_SCHEDULE

    tmp = tmp_path_factory.mktemp("demo")
    rate = get_settings().sample_rate
    catalog = render_catalog(rate)

    library = tmp / "library"
    library.mkdir()
    for name, samples in catalog.items():
        write_wav(samples, rate, library / f"{name}.wav")

    rng = np.random.default_rng(20240601)
    query_dir = tmp / "queries"
    query_dir.mkdir()
    rendered: list[dict] = []
    for entry in schedule:
        if entry["expected_song"] is None:
            samples = (0.3 * rng.standard_normal(
                int(entry["duration_seconds"] * rate))).astype(np.float32)
        else:
            src = catalog[entry["expected_song"]]
            start = int(entry["source_offset_seconds"] * rate)
            samples = src[start: start + int(entry["duration_seconds"] * rate)].copy()
            if entry["noise_amplitude"]:
                samples = (entry["gain"] * samples
                           + entry["noise_amplitude"] * rng.standard_normal(samples.size)
                           ).astype(np.float32)
            samples = np.clip(samples, -1, 1).astype(np.float32)
        path = query_dir / Path(entry["file"]).name
        write_wav(samples, rate, path)
        rendered.append({**entry, "path": path})

    repo = FingerprintRepository()
    results = index_directory(library, repo)
    assert all(r.ok for r in results)
    return rendered, repo


def importlib_util_load(module_name: str):
    """Load ``examples/make_demo_package.py`` and execute its module body."""
    import importlib.util

    path = _EXAMPLES / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # fills module.QUERIES
    return module


class TestDemoKnownAnswers:
    def test_every_query_matches_expected_song(self, demo) -> None:
        """Core regression: each known query resolves to its known song."""
        rendered, repo = demo
        matcher = Matcher(repo)
        for entry in rendered:
            output = recognize_file(entry["path"], matcher)
            expected = entry["expected_song"]
            if expected is None:
                assert not output.is_match, (
                    f"{entry['file']} (unknown audio) must not match, got "
                    f"{output.best.title if output.best else None}")
                continue
            assert output.is_match, (
                f"{entry['file']} failed to match {expected}")
            assert output.best.title == expected, (
                f"{entry['file']} matched the wrong song: "
                f"{output.best.title} != {expected}")

    def test_clean_query_offsets_are_accurate(self, demo) -> None:
        """Clean excerpts align to their true source offset within 0.3 s."""
        rendered, repo = demo
        matcher = Matcher(repo)
        for entry in rendered:
            if entry["expected_song"] is None or entry["noise_amplitude"]:
                continue
            output = recognize_file(entry["path"], matcher)
            assert output.is_match
            assert output.best.offset_seconds == pytest.approx(
                entry["source_offset_seconds"], abs=0.3), entry["file"]

    def test_noisy_queries_beat_confidence_threshold(self, demo) -> None:
        rendered, repo = demo
        matcher = Matcher(repo, tolerance=1)
        noisy = [e for e in rendered if e["noise_amplitude"]]
        assert noisy, "manifest should contain noisy queries"
        for entry in noisy:
            output = recognize_file(entry["path"], matcher)
            assert output.is_match and output.best.title == entry["expected_song"], (
                entry["file"])

    def test_unknown_audio_never_matches(self, demo) -> None:
        rendered, repo = demo
        unknown = [e for e in rendered if e["expected_song"] is None]
        assert unknown
        for entry in unknown:
            output = recognize_file(entry["path"], Matcher(repo))
            assert not output.is_match, entry["file"]

    def test_manifest_schedule_is_consistent(self) -> None:
        """The known-answers schedule has matches, noise cases and unknowns."""
        schedule = importlib_util_load("make_demo_package").QUERY_SCHEDULE
        assert len(schedule) >= 6
        assert any(q["expected_song"] is None for q in schedule)
        assert any(q["noise_amplitude"] for q in schedule)
        assert any(q["gain"] != 1.0 for q in schedule)
