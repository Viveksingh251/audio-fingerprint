"""Central, validated configuration via pydantic-settings.

Every knob of the DSP pipeline, matching layer and infrastructure is a
field here and can be overridden through environment variables or a
`.env` file (see `.env.example`). Import the cached instance via
``get_settings()``; it is parsed once per process.

Validation guarantees structurally-sane DSP parameters at import time —
e.g. hop < window, window fits inside the FFT, positive rates — so bad
configurations fail fast with a clear message instead of producing
silent garbage fingerprints.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Window types supported by signal.windows.make_window.
SUPPORTED_WINDOWS = ("hamming", "hann", "blackman", "box")

# Quality/speed presets. Each overrides DSP knobs; explicit env vars still
# win because presets only fill unset fields at apply time.
#
#   fast      — 8 kHz, 1024-pt FFT, larger hop: ~6x less CPU, coarser
#               frequency resolution (~8 Hz/bin); fine for clean audio and
#               mobile/edge devices.
#   balanced  — 22 kHz, 4096-pt FFT (default): good accuracy/speed trade-off.
#   accurate  — 44 kHz, 8192-pt FFT, smaller hop: best noise robustness and
#               time precision, ~6-8x more CPU and memory.
QUALITY_PRESETS: dict[str, dict[str, float | int | str]] = {
    "fast": {
        "sample_rate": 8000,
        "n_fft": 1024,
        "win_length": 1024,
        "hop_length": 512,
    },
    "balanced": {
        "sample_rate": 22050,
        "n_fft": 4096,
        "win_length": 4096,
        "hop_length": 512,
    },
    "accurate": {
        "sample_rate": 44100,
        "n_fft": 8192,
        "win_length": 8192,
        "hop_length": 256,
    },
}


class Settings(BaseSettings):
    """Application-wide settings (all overridable via env / .env)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── App ──────────────────────────────────────────────────────
    app_name: str = "audio-fingerprint-shazam"
    app_env: str = Field(default="dev", description="dev | test | prod")
    log_level: str = "INFO"
    log_json: bool = Field(default=True, description="Emit structured JSON logs")

    # ── Audio / DSP ──────────────────────────────────────────────
    # 22050 Hz halves the work vs CD rate and is plenty for band-limited
    # fingerprints; override to 44100 for maximum fidelity.
    sample_rate: int = Field(default=22050, gt=0, le=192_000)
    n_fft: int = Field(default=4096, gt=0, description="FFT size (freq resolution)")
    win_length: int = Field(default=4096, gt=0, description="Analysis window length")
    hop_length: int = Field(default=512, gt=0, description="Samples between frames (overlap)")
    # Hamming: lower side lobes than Hann -> cleaner, more stable peaks.
    window: str = "hamming"

    # ── Fingerprinting ───────────────────────────────────────────
    peak_threshold_db: float = Field(default=-20.0, description="dB floor for peak candidates")
    # Neighborhood (in frames, each direction) for local-maxima peak detection.
    peak_neighborhood_size: int = Field(default=10, ge=1, description="Local-max radius in frames")
    min_peak_distance: int = Field(default=3, ge=1, description="Min (f, t) distance between peaks")
    # Combinatorial hashing: peaks paired with each anchor (fan-out).
    fan_value: int = Field(default=5, ge=1, le=64)
    min_hash_time_delta: int = Field(default=1, ge=0)
    max_hash_time_delta: int = Field(default=200, gt=0)
    target_zone_size: int = Field(default=200, gt=0, description="Max frame distance for pair candidates")

    # ── Matching ─────────────────────────────────────────────────
    match_min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    match_delta_tolerance: int = Field(
        default=0, ge=0, description="Allowed frame jitter (+/- frames) around Δt peak",
    )
    match_min_aligned_hashes: int = Field(
        default=1, ge=1, description="Minimum aligned hashes for a candidate track",
    )
    match_max_candidates: int = Field(default=5000, gt=0, description="Cap on DB rows scanned per query")

    # ── Storage paths ────────────────────────────────────────────
    song_library_dir: Path = Path("data/index")          # offline indexing source
    query_snippets_dir: Path = Path("data/queries")      # sample queries / demo assets
    fingerprint_db_path: Path = Path("data/fingerprints.db")  # default SQLite file

    # ── Database ─────────────────────────────────────────────────
    # If unset, derived from fingerprint_db_path as sqlite:///<path>.
    database_url: str | None = None

    # ── API ──────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, gt=0, le=65535)
    api_max_upload_mb: int = Field(default=25, gt=0)
    # Comma-separated origins for the browser clients; "*" for dev.
    cors_origins: str = "*"
    # Auth: comma-separated API keys (empty = auth disabled). Clients send
    # 'Authorization: Bearer <key>' or 'X-API-Key: <key>'.
    api_keys: str = ""
    # Requests per minute per key (or per IP if auth off); 0 disables.
    rate_limit_per_minute: int = Field(default=0, ge=0)
    # Webhooks: comma-separated URLs notified (POST) when batch indexing or a
    # recognition completes. Empty disables.
    webhook_urls: str = ""
    webhook_timeout_seconds: float = Field(default=5.0, gt=0)
    webhook_max_retries: int = Field(default=2, ge=0)
    # Batch indexing: how many files one background job processes concurrently.
    batch_workers: int = Field(default=2, ge=1, le=16)
    # Quality/speed preset: "fast" (mobile), "balanced", "accurate".
    quality_preset: str = "balanced"

    # ── Optional Redis cache ─────────────────────────────────────
    redis_enabled: bool = False
    redis_url: str = "redis://localhost:6379/0"
    redis_ttl_seconds: int = Field(default=3600, gt=0)

    # ── Validation ───────────────────────────────────────────────
    @model_validator(mode="after")
    def _validate(self) -> Settings:
        if self.window not in SUPPORTED_WINDOWS:
            raise ValueError(
                f"window must be one of {SUPPORTED_WINDOWS}, got {self.window!r}"
            )
        if self.win_length > self.n_fft:
            raise ValueError(
                f"win_length ({self.win_length}) must not exceed n_fft ({self.n_fft})"
            )
        if self.hop_length > self.win_length:
            raise ValueError(
                f"hop_length ({self.hop_length}) must not exceed win_length ({self.win_length})"
            )
        if self.min_hash_time_delta > self.max_hash_time_delta:
            raise ValueError(
                "min_hash_time_delta must be <= max_hash_time_delta "
                f"({self.min_hash_time_delta} > {self.max_hash_time_delta})"
            )
        if self.target_zone_size < self.max_hash_time_delta:
            raise ValueError(
                "target_zone_size must be >= max_hash_time_delta "
                f"({self.target_zone_size} < {self.max_hash_time_delta})"
            )
        if self.app_env not in ("dev", "test", "prod"):
            raise ValueError(f"app_env must be dev|test|prod, got {self.app_env!r}")
        if self.quality_preset not in QUALITY_PRESETS:
            raise ValueError(
                f"quality_preset must be one of {sorted(QUALITY_PRESETS)}, got {self.quality_preset!r}"
            )
        return self

    # ── Derived values ───────────────────────────────────────────
    @property
    def effective_database_url(self) -> str:
        """Resolved DB URL: ``database_url`` if set, else SQLite file."""
        if self.database_url:
            url = self.database_url
            if url.startswith("postgres://"):  # legacy scheme
                url = url.replace("postgres://", "postgresql+psycopg2://", 1)
            return url
        return f"sqlite:///{self.fingerprint_db_path}"

    @property
    def frames_per_second(self) -> float:
        """Spectrogram time resolution."""
        return self.sample_rate / self.hop_length

    @property
    def hz_per_bin(self) -> float:
        """Spectrogram frequency resolution."""
        return self.sample_rate / self.n_fft

    @property
    def overlap_percent(self) -> float:
        """Window overlap as a percentage (0–100)."""
        return 100.0 * (self.win_length - self.hop_length) / self.win_length


@lru_cache
def get_settings() -> Settings:
    """Return the (cached) settings instance with the quality preset applied.

    ``QUALITY_PRESET`` (fast / balanced / accurate) overrides the DSP knobs
    unless they were explicitly set via env vars — the preset only fills
    fields still at their defaults.
    """
    return apply_quality_preset(Settings())


def apply_quality_preset(settings: Settings) -> Settings:
    """Overlay the configured ``quality_preset`` onto unset DSP fields.

    Only fields left at their constructor defaults are overridden, so an
    explicit ``N_FFT=...`` env var always wins over the preset.
    """
    preset = QUALITY_PRESETS.get(settings.quality_preset)
    if not preset or settings.quality_preset == "balanced":
        return settings  # balanced == constructor defaults
    data = settings.model_dump()
    data.update(preset)
    return Settings(**data)
