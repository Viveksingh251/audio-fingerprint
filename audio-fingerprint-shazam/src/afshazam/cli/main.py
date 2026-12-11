"""Command-line interface.

Installable entry point: ``afshazam`` (declared in pyproject.toml).

Commands:
    afshazam index <path>         Index a file or directory.
    afshazam recognize <file>     Recognize an audio file.
    afshazam recognize --mic      Record from the microphone and recognize.
    afshazam listen [seconds]     Record from the mic and recognize.
    afshazam list-songs           List indexed songs.
    afshazam stats                Show database statistics.
    afshazam wipe                 Delete all indexed data (dev).
"""

from __future__ import annotations

import logging

import click
from rich.console import Console
from rich.table import Table

from ..fingerprint.fingerprinter import EmptyFingerprintError

# Legacy Windows consoles (cp1252) can't encode the fancy glyphs rich emits,
# which crashes printing. Fall back to ASCII-only output there.
console = Console(safe_box=False)


@click.group()
@click.version_option(package_name="audio-fingerprint-shazam")
@click.option("-v", "--verbose", is_flag=True, help="Enable debug logging.")
def cli(verbose: bool) -> None:
    """audio-fingerprint-shazam — index and recognize music via fingerprints."""
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO)


@cli.command()
@click.argument("path", type=click.Path(exists=True, path_type=str))
@click.option("--recursive", is_flag=True, help="Recurse into subdirectories.")
def index(path: str, recursive: bool) -> None:
    """Index an audio file or every audio file under PATH."""
    from pathlib import Path

    from ..pipelines.index_pipeline import index_directory, index_file

    target = Path(path)
    if target.is_dir():
        results = index_directory(target, recursive=recursive)
        table = Table(title=f"Indexed {target}")
        table.add_column("File")
        table.add_column("Track ID", justify="right")
        table.add_column("Hashes", justify="right")
        table.add_column("Status")
        for r in results:
            status = "error: " + (r.error or "") if not r.ok else ("skipped (dup)" if r.deduplicated else "ok")
            table.add_row(r.path.name, str(r.track_id), str(r.n_hashes), status)
        console.print(table)
    else:
        try:
            result = index_file(target)
        except EmptyFingerprintError as exc:
            console.print(f"[red]Cannot index {target.name}: {exc}[/red]")
            raise SystemExit(1) from exc
        console.print(f"[green]Indexed[/green] {target.name} → track {result.track_id} "
                      f"({result.n_hashes} hashes)")


@cli.command()
@click.argument("file", type=click.Path(exists=True, path_type=str), required=False)
@click.option("--mic", is_flag=True, help="Record from the microphone instead of reading a file.")
@click.option("--seconds", "-s", default=5.0, show_default=True, help="Recording length with --mic.")
def recognize(file: str | None, mic: bool, seconds: float) -> None:
    """Recognize an audio FILE, or the microphone with --mic."""
    if mic:
        if file:
            raise click.UsageError("Provide either FILE or --mic, not both.")
        from ..pipelines.recognize_pipeline import recognize_microphone

        console.print(f"[dim]Recording {seconds:.0f}s from the microphone…[/dim]")
        try:
            output = recognize_microphone(seconds)
        except ImportError as exc:
            console.print(f"[red]{exc}[/red]")
            raise SystemExit(1) from exc
        except EmptyFingerprintError as exc:
            console.print(f"[red]Recording unusable: {exc}[/red]")
            raise SystemExit(1) from exc
        _print_recognition(output)
        return

    if file is None:
        raise click.UsageError("Provide an audio FILE, or use --mic to record.")

    from ..pipelines.recognize_pipeline import recognize_file

    try:
        output = recognize_file(file)
    except EmptyFingerprintError as exc:
        console.print(f"[red]{file} is unusable for recognition: {exc}[/red]")
        raise SystemExit(1) from exc
    _print_recognition(output)


@cli.command("list-songs")
@click.option("--limit", "-n", default=100, show_default=True, help="Maximum songs to show.")
def list_songs(limit: int) -> None:
    """List every indexed song with its fingerprint count."""
    from ..database.repository import FingerprintRepository

    repo = FingerprintRepository()
    tracks = repo.list_tracks(limit=limit)
    if not tracks:
        console.print("[yellow]No songs indexed yet — run `afshazam index <path>`.[/yellow]")
        return
    table = Table(title=f"Indexed songs ({repo.count_tracks()} total)")
    table.add_column("ID", justify="right")
    table.add_column("Title")
    table.add_column("Artist")
    table.add_column("Duration", justify="right")
    table.add_column("Hashes", justify="right")
    for t in tracks:
        artist = t.artist or "—"
        duration = f"{t.duration_seconds:.1f}s" if t.duration_seconds else "—"
        table.add_row(str(t.id), t.title, artist, duration,
                      str(repo.count_hashes_for_track(t.id)))
    console.print(table)


@cli.command()
@click.option("--seconds", "-s", default=5.0, show_default=True, help="Recording length.")
def listen(seconds: float) -> None:
    """Record from the microphone and recognize the snippet.

    Requires: pip install sounddevice
    """
    try:
        from ..pipelines.recognize_pipeline import recognize_microphone

        output = recognize_microphone(seconds)
        _print_recognition(output)
    except ImportError as exc:
        console.print(f"[red]{exc}[/red]")


@cli.command()
def stats() -> None:
    """Show database statistics."""
    from ..config import get_settings
    from ..database.cache import HashCache
    from ..database.repository import FingerprintRepository

    repo = FingerprintRepository()
    settings = get_settings()
    total_hashes = sum(repo.count_hashes_for_track(t.id) for t in repo.list_tracks(limit=10_000))

    table = Table(title="Fingerprint database")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Tracks", str(repo.count_tracks()))
    table.add_row("Total fingerprints", f"{total_hashes:,}")
    table.add_row("Backend", settings.effective_database_url.split("://")[0])
    table.add_row("Cache", "enabled" if HashCache().enabled else "disabled")
    table.add_row("Sample rate", f"{settings.sample_rate:,} Hz")
    table.add_row("FFT / hop", f"{settings.n_fft} / {settings.hop_length}")
    table.add_row("Fan-out", str(settings.fan_value))
    table.add_row("Min confidence", f"{settings.match_min_confidence:.0%}")
    console.print(table)
    if repo.count_tracks():
        console.print("[dim]Per-song breakdown: afshazam list-songs[/dim]")


@cli.command("init-db")
@click.option("--migrate", is_flag=True, help="Run Alembic migrations instead of create_all().")
def init_db_cmd(migrate: bool) -> None:
    """Initialize or migrate the fingerprint database schema."""
    from ..database.migrations import init_db

    init_db(use_migrations=migrate)
    console.print("[green]Database initialized.[/green]")


@cli.command()
@click.confirmation_option(prompt="Delete ALL tracks and fingerprints?")
def wipe() -> None:
    """Delete all tracks and fingerprints."""
    from ..database.repository import FingerprintRepository

    FingerprintRepository().wipe()
    console.print("[yellow]Database wiped.[/yellow]")


def _can_encode(ch: str) -> bool:
    """True if the active console encoding can represent *ch* (cp1252-safe)."""
    try:
        ch.encode(getattr(console.file, "encoding", "utf-8") or "utf-8")
        return True
    except (LookupError, UnicodeEncodeError):
        return False


def _print_recognition(output) -> None:
    """Pretty-print a RecognitionOutput."""
    from ..matching.matcher import RecognitionOutput

    assert isinstance(output, RecognitionOutput)
    console.print(f"[dim]query: {output.query_hashes} hashes, "
                  f"{output.matched_hashes} matched, {output.duration_seconds:.1f}s[/dim]")
    if not output.is_match:
        console.print("[red]No match.[/red]")
        if output.matches:
            best = output.matches[0]
            console.print(f"Closest: {best.title} (confidence {best.confidence:.2f})")
        return
    best = output.matches[0]
    mark = "OK"
    try:
        "\u2713".encode(getattr(console.file, "encoding", "utf-8") or "utf-8")
        mark = "\u2713"
    except (LookupError, UnicodeEncodeError):
        pass
    sep = "—" if _can_encode("—") else "-"
    dot = "·" if _can_encode("·") else "|"
    console.print(f"[bold green]{mark} {best.title}[/bold green]"
                  + (f" {sep} {best.artist}" if best.artist else ""))
    console.print(f"  confidence {best.confidence:.0%} {dot} "
                  f"aligned at {best.offset_seconds:.1f}s into the track")
    if len(output.matches) > 1:
        console.print("  runners-up:")
        for m in output.matches[1:]:
            console.print(f"    - {m.title} ({m.confidence:.0%})")


if __name__ == "__main__":  # pragma: no cover
    cli()
