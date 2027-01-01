"""Bar-level attributes in a step prompt belong to the window's bars: window bar i carries the
attributes of absolute bar start_bar + i, for analyzer values and per-bar overrides alike."""

from __future__ import annotations

from pathlib import Path

from conftest import make_bar, make_note

import midigpt._core as _core
from midigpt._types import Score, Track
from midigpt.inference import GenerationRequest, InferenceConfig, TrackPrompt
from midigpt.inference.engine import InferenceEngine
from midigpt.inference.session import _window_local_bar_attributes
from midigpt.tokenizer import Tokenizer

MODELS = Path(__file__).resolve().parents[3] / "models"


class _PromptOnlyModel:
    def max_context(self):
        return 4096


def test_window_local_bar_attributes_renumbers_and_drops_bars_before_window():
    score = Score(tracks=[Track(bars=[make_bar() for _ in range(4)],
                                attributes={"key_signature": 3, "bar_Tension_0": 1, "bar_Tension_2": 5})])
    out = _window_local_bar_attributes(score, 2)
    assert out.tracks[0].attributes == {"key_signature": 3, "bar_Tension_0": 5}
    assert score.tracks[0].attributes == {"key_signature": 3, "bar_Tension_0": 1, "bar_Tension_2": 5}
    assert _window_local_bar_attributes(score, 0) is score


def test_step_prompt_bar_attributes_follow_the_window():
    tok = Tokenizer(_core.EncoderConfig.from_json((MODELS / "prism_encoder.json").read_text()))
    eng = InferenceEngine(_PromptOnlyModel(), tok, tok._analyzer)
    eng._initial_kv = ()
    vocab = tok._vocab
    n_bars, change = 32, 20
    chords = Track(bars=[make_bar([make_note(pitch=60 + 4 * i, onset=0, dur=47) for i in range(1 if b < change else 3)])
                         for b in range(n_bars)], instrument=0)
    bass = Track(bars=[make_bar([make_note(pitch=40, onset=12 * i, dur=11) for i in range(4)]) for _ in range(n_bars)],
                 instrument=33)
    score = Score(tracks=[chords, bass], resolution=12)
    req = GenerationRequest(
        tracks=[TrackPrompt(id=0, bars=[]),
                TrackPrompt(id=1, bars=[24, 25, 26, 27], bar_attributes={25: {"bar_max_polyphony": 7}})],
        config=InferenceConfig(seed=0, model_dim=16),
    )
    measured, steps = eng.session(score, req)._measure_plan()
    start = steps[0].start_bar
    assert start > 0

    per_track, t = [], -1
    for i in measured[0][0]:
        tt = vocab.get_type(i)
        if tt == _core.TokenType.Track:
            per_track.append([])
            t += 1
        elif tt == _core.TokenType.Bar:
            per_track[t].append(None)
        elif tt == _core.TokenType.BarLevelOnsetPolyphonyMax and per_track[t]:
            per_track[t][-1] = vocab.decode(i)[1]

    attr = tok._analyzer.get("bar_max_polyphony")
    n = len(per_track[0])
    assert per_track[0] == [attr.quantize(attr.compute(score, 0, start + b)) for b in range(n)]
    expected_bass = [attr.quantize(attr.compute(score, 1, start + b)) for b in range(n)]
    expected_bass[25 - start] = 7
    assert per_track[1] == expected_bass
