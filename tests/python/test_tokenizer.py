"""Tests for `midigpt.tokenizer.tokenizer` (test plan section 3.4).

Covers:
  - Vocabulary invariants on a tokenizer built from `ghost_config`.
  - `Tokenizer.encode` output type / range / attribute-mutation semantics.
  - `encode → decode` roundtrip preserves pitches.
  - `resample_delta`: no-op fast-path, 12↔480 scaling, delta application,
    clamp-at-zero.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable

import pytest
from conftest import make_bar, make_note, melodic_track

import midigpt._core as _core
from midigpt._types import Bar, Note, Score, Track
from midigpt.tokenizer.tokenizer import Tokenizer, resample_delta


# --------------------------------------------------------------------------- #
#  vocab_size invariants
# --------------------------------------------------------------------------- #
def _nonzero_ranges(vocab: _core.Vocabulary) -> dict[str, tuple[int, int]]:
    out = {}
    for name, tt in _core.TokenType.__members__.items():
        if vocab.domain_size(tt) > 0:
            out[name] = vocab.range(tt)
    return out


def test_vocab_size_is_positive(ghost_tokenizer: Tokenizer) -> None:
    assert ghost_tokenizer.vocab_size() > 0


def test_vocab_size_covers_all_token_type_ranges(ghost_tokenizer: Tokenizer, ghost_config) -> None:
    """vocab_size must be exactly the max end of every populated domain range.

    The Vocabulary is laid out as contiguous, non-overlapping ranges starting
    at 0; therefore `vocab_size` == max(range.end) over all non-empty domains.
    """
    vocab = ghost_tokenizer._vocab
    ranges = _nonzero_ranges(vocab)
    assert ranges, "no populated token domains"
    starts = [s for s, _ in ranges.values()]
    ends = [e for _, e in ranges.values()]
    assert min(starts) == 0
    assert max(ends) == ghost_tokenizer.vocab_size()


def test_every_token_id_is_in_some_domain(ghost_tokenizer: Tokenizer) -> None:
    """The union of all non-empty domain ranges must cover [0, vocab_size)."""
    vocab = ghost_tokenizer._vocab
    covered = bytearray(ghost_tokenizer.vocab_size())
    for _, (s, e) in _nonzero_ranges(vocab).items():
        for i in range(s, e):
            covered[i] = 1
    assert all(covered), "some token ids lie outside any domain range"


# --------------------------------------------------------------------------- #
#  encode: type / value-range / attribute-mutation
# --------------------------------------------------------------------------- #
def test_encode_returns_list_of_ints(ghost_tokenizer: Tokenizer, simple_score: Score) -> None:
    tokens = ghost_tokenizer.encode(simple_score)
    assert isinstance(tokens, list)
    assert len(tokens) > 0
    assert all(isinstance(t, int) for t in tokens)


def test_encode_token_ids_within_vocab(ghost_tokenizer: Tokenizer, simple_score: Score) -> None:
    tokens = ghost_tokenizer.encode(simple_score)
    V = ghost_tokenizer.vocab_size()
    assert tokens, "expected at least one token"
    assert min(tokens) >= 0
    assert max(tokens) < V


def test_encode_compute_attributes_false_does_not_mutate_track(
    ghost_tokenizer: Tokenizer, simple_score: Score
) -> None:
    """With compute_attributes=False, track.attributes must be unchanged."""
    before = [dict(t.attributes) for t in simple_score.tracks]
    ghost_tokenizer.encode(simple_score, compute_attributes=False)
    after = [dict(t.attributes) for t in simple_score.tracks]
    assert before == after


def test_encode_compute_attributes_true_populates_track_attributes(
    ghost_tokenizer: Tokenizer, simple_score: Score
) -> None:
    """Sanity counter-check: compute_attributes=True DOES populate attrs.

    Without this, the previous test would be trivially satisfied by an encoder
    that never writes attributes at all.
    """
    before = dict(simple_score.tracks[0].attributes)
    ghost_tokenizer.encode(simple_score, compute_attributes=True)
    after = dict(simple_score.tracks[0].attributes)
    assert len(after) > len(before), (
        f"expected attributes to be populated; before={before} after={after}"
    )


def test_encode_emits_bar_level_pitch_class_set(simple_score: Score) -> None:
    """prism's encoder config has a PitchClassSet domain; the analyzer's value
    must reach the token stream once per bar, and decode back to the same key."""
    from conftest import MODELS_DIR

    spec = json.loads((MODELS_DIR / "prism_encoder.json").read_text())
    for entry in spec["attribute_controls"]:
        if entry["name"] == "pitch_class_set":
            entry["params"] = {"legacy_key": False}  # as in a config for a new training
    cfg = _core.EncoderConfig.from_json(json.dumps(spec))
    tok = Tokenizer(cfg)
    vocab = tok._vocab
    ids = tok.encode(simple_score)
    pcs = [vocab.decode(i) for i in ids if vocab.get_type(i) == _core.TokenType.PitchClassSet]
    n_bars = len(simple_score.tracks[0].bars)
    assert len(pcs) == n_bars
    decoded = tok.decode(ids, resample=False)
    assert all(f"bar_PitchClassSet_{b}" in decoded.tracks[0].attributes for b in range(n_bars))


# --------------------------------------------------------------------------- #
#  encode → decode roundtrip
# --------------------------------------------------------------------------- #
def _all_pitches(score: Score) -> list[int]:
    return [n.pitch for t in score.tracks for b in t.bars for n in b.notes]


def test_encode_decode_roundtrip_preserves_track_count(
    ghost_tokenizer: Tokenizer, simple_score: Score
) -> None:
    tokens = ghost_tokenizer.encode(simple_score)
    decoded = ghost_tokenizer.decode(tokens)
    assert isinstance(decoded, Score)
    assert len(decoded.tracks) == len(simple_score.tracks)


def test_encode_decode_roundtrip_preserves_pitches(
    ghost_tokenizer: Tokenizer, simple_score: Score
) -> None:
    original_pitches = sorted(_all_pitches(simple_score))
    assert original_pitches, "fixture has no notes"

    tokens = ghost_tokenizer.encode(simple_score)
    decoded = ghost_tokenizer.decode(tokens)
    decoded_pitches = sorted(_all_pitches(decoded))

    # Encoder may not generate notes in empty bars or compress identical
    # consecutive events, but every original pitch should appear (as a
    # multiset, original ⊆ decoded — usually equal).
    assert decoded_pitches == original_pitches, (
        f"pitch multiset changed: {original_pitches} -> {decoded_pitches}"
    )


# --------------------------------------------------------------------------- #
#  resample_delta
# --------------------------------------------------------------------------- #
def _make_zero_delta_score(res: int = 12) -> Score:
    """Single track, 1 bar, two notes, all deltas zero."""
    n1 = make_note(pitch=60, onset=0, dur=res, delta=0)
    n2 = make_note(pitch=64, onset=res, dur=res, delta=0)
    bar = make_bar([n1, n2])
    track = Track(bars=[bar], instrument=0, track_type="melodic")
    return Score(tracks=[track], resolution=res, tempo=500000)


def test_resample_delta_noop_returns_same_object_when_resolutions_match() -> None:
    """When source==target res AND all deltas are zero, returns score unchanged."""
    score = _make_zero_delta_score(res=12)
    onset_before = score.tracks[0].bars[0].notes[0].onset_ticks
    dur_before = score.tracks[0].bars[0].notes[0].duration_ticks

    out = resample_delta(score, source_res=12, target_res=12, use_delta=False)

    # Fast-path: returns the same object (identity), nothing rewritten.
    assert out is score
    assert score.resolution == 12
    assert score.tracks[0].bars[0].notes[0].onset_ticks == onset_before
    assert score.tracks[0].bars[0].notes[0].duration_ticks == dur_before


def test_resample_delta_12_to_480_scales_onset_and_duration_by_40() -> None:
    """At resolution 12: onset=12, dur=12 -> at 480: onset=480, dur=480."""
    score = _make_zero_delta_score(res=12)
    out = resample_delta(score, source_res=12, target_res=480, use_delta=False)

    assert out.resolution == 480
    notes = out.tracks[0].bars[0].notes
    assert notes[0].onset_ticks == 0
    assert notes[0].duration_ticks == 12 * 40
    assert notes[1].onset_ticks == 12 * 40
    assert notes[1].duration_ticks == 12 * 40
    # delta is reset to 0 after resampling.
    assert all(n.delta == 0 for n in notes)


def test_resample_delta_480_to_12_scales_down_and_rounds() -> None:
    """480 -> 12 should divide by 40 (rounding). 481 -> 12."""
    score = _make_zero_delta_score(res=480)
    # Tweak a note to a non-multiple of 40 to exercise truncation.
    n = score.tracks[0].bars[0].notes[0]
    n.onset_ticks = 481  # → int(12 * 481 / 480) = int(12.025) = 12
    n.duration_ticks = 481  # → 12

    out = resample_delta(score, source_res=480, target_res=12, use_delta=False)

    assert out.resolution == 12
    resampled = out.tracks[0].bars[0].notes[0]
    assert resampled.onset_ticks == 12
    assert resampled.duration_ticks == 12


def test_resample_delta_rounds_to_nearest_cell() -> None:
    """Triplet 8ths from a 220-tpq file arrive at 480 tpq one tick early
    (39, 159, ...); each must land on its 12-tpq cell, not the one before."""
    score = _make_zero_delta_score(res=480)
    n0, n1 = score.tracks[0].bars[0].notes
    n0.onset_ticks, n0.duration_ticks = 39, 119  # 0.975 cell, 2.975 cells
    n1.onset_ticks = 1905  # 47.6 cells: must stay in this 48-cell bar
    out = resample_delta(score, source_res=480, target_res=12, use_delta=False)
    n0, n1 = out.tracks[0].bars[0].notes
    assert (n0.onset_ticks, n0.duration_ticks) == (1, 3)
    assert n1.onset_ticks == 47


def test_resample_delta_ignores_delta_when_use_delta_false() -> None:
    """use_delta=False must ignore note.delta entirely, even cross-resolution.

    This is the guarantee that lets emit_delta_tokens=false configs (yellow,
    prism, ghost) get byte-identical output regardless of what an upstream
    reader populates into note.delta.
    """
    score = _make_zero_delta_score(res=480)
    n = score.tracks[0].bars[0].notes[0]
    n.onset_ticks = 481
    n.delta = 200  # would corrupt onset badly if ever added in raw form

    out = resample_delta(score, source_res=480, target_res=12, use_delta=False)

    resampled = out.tracks[0].bars[0].notes[0]
    assert resampled.onset_ticks == 12  # unchanged vs. the zero-delta case
    assert resampled.delta == 0


def test_resample_delta_use_delta_true_folds_residual_across_resolutions() -> None:
    """use_delta=True: true continuous position is preserved across a rescale.

    onset=481 raw ticks at source_res=480 with no delta is the true position
    481/480 = 1.0021 (in target_res=12 units: 12*481/480 = 12.025). Encode
    that same true position instead as onset=480 (exact) + delta capturing
    the "+1 raw tick" leftover, and confirm resampling to 12 recovers the
    same truncated onset (12) plus a nonzero leftover delta rather than
    silently discarding it.
    """
    score = _make_zero_delta_score(res=480)
    n = score.tracks[0].bars[0].notes[0]
    n.onset_ticks = 480
    n.delta = 1  # true position = 480 + 1/480 source_res units

    out = resample_delta(score, source_res=480, target_res=12, use_delta=True)

    resampled = out.tracks[0].bars[0].notes[0]
    # true_pos = (480 + 1/480) * (12/480) = 12.025 -> truncates to 12.
    assert resampled.onset_ticks == 12
    # leftover residual (0.025 of a target_res cell) becomes the new delta.
    assert resampled.delta == round(0.025 * 12)


def test_resample_delta_applies_delta_to_onset() -> None:
    """use_delta=True folds delta/source_res into the true position before
    rescaling; at scale=1 with |delta| < source_res this is an identity
    (nothing to truncate away), unlike the old "add raw delta post-rescale"
    contract this superseded (that contract mixed units and was only ever
    exercised at scale=1, never by the real 480<->12<->1920 pipeline).
    """
    score = _make_zero_delta_score(res=12)
    score.tracks[0].bars[0].notes[1].delta = 5

    out = resample_delta(score, source_res=12, target_res=12, use_delta=True)

    n0, n1 = out.tracks[0].bars[0].notes
    assert n0.onset_ticks == 0
    assert n0.delta == 0
    assert n1.onset_ticks == 12  # unchanged: identity at scale=1
    assert n1.delta == 5  # round-trips: residual = 5/12, *12 = 5


def test_resample_delta_clamps_negative_at_zero() -> None:
    """A large negative delta must clamp resulting onset at 0, not go negative."""
    score = _make_zero_delta_score(res=12)
    # Onset 12 - 1000/12 would be deeply negative; must clamp to 0.
    score.tracks[0].bars[0].notes[1].delta = -1000

    out = resample_delta(score, source_res=12, target_res=12, use_delta=True)

    n1 = out.tracks[0].bars[0].notes[1]
    assert n1.onset_ticks == 0
