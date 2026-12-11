"""Matching: hash lookup, time-delta voting, confidence scoring."""

from __future__ import annotations

from .matcher import Matcher, MatchResult, MatchTimings, RecognitionOutput

__all__ = ["MatchResult", "MatchTimings", "Matcher", "RecognitionOutput"]
