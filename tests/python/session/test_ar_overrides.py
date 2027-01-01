"""Overrides on autoregressive tracks are forced on the track and bars they were set for: on a whole track and on one
continued from a later bar, wherever the track is in the score, and not on other tracks."""

from __future__ import annotations

import copy
from pathlib import Path

import midigpt._core as _core
import pytest
import torch
from conftest import make_bar, make_note

from midigpt._types import Score, Track
from midigpt.inference import GenerationRequest, InferenceConfig, TrackPrompt
from midigpt.inference.engine import InferenceEngine
from midigpt.inference.model.gpt2 import GPT2Config, GPT2LMHeadModel
from midigpt.tokenizer import Tokenizer

MODELS = Path(__file__).resolve().parents[3] / "models"
TT = _core.TokenType
BAR_ATTRS = (TT.BarLevelOnsetDensity, TT.BarLevelOnsetPolyphonyMin, TT.BarLevelOnsetPolyphonyMax)


class _PromptOnlyModel:
    def max_context(self):
        return 4096


@pytest.fixture(scope="module")
def engine():
    tok = Tokenizer(_core.EncoderConfig.from_json((MODELS / "prism_encoder.json").read_text()))
    eng = InferenceEngine(_PromptOnlyModel(), tok, tok._analyzer)
    eng._initial_kv = ()
    return eng


@pytest.fixture(scope="module")
def tiny_scorer(engine):
    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=engine._tokenizer.vocab_size(), n_positions=2048, n_embd=16, n_layer=1, n_head=2
    )
    model = GPT2LMHeadModel(config)
    for p in model.parameters():
        if p.dim() >= 2:
            torch.nn.init.normal_(p, std=0.02)
    model.eval()
    return InferenceEngine(model, engine._tokenizer, engine._analyzer)


def _score(n_tracks, n_bars):
    return Score(
        tracks=[
            Track(
                bars=[
                    make_bar([make_note(pitch=40 + t, onset=12 * i, dur=11) for i in range(4)])
                    for _ in range(n_bars)
                ],
                instrument=t,
            )
            for t in range(n_tracks)
        ],
        resolution=12,
    )


def _states(engine, score, prompts, **cfg):
    """(step, SessionState) for each planned step."""
    session = engine.session(
        score,
        GenerationRequest(tracks=prompts, config=InferenceConfig(seed=0, model_dim=16, **cfg)),
    )
    _, steps = session._measure_plan()
    for step in steps:
        _, state, *_ = session._prepare_state(
            copy.deepcopy(session._score), step, emit_snapshot=False
        )
        yield step, state


def _legal(state, vocab, token_type):
    lo, hi = vocab.range(token_type)
    mask = state.logit_mask()
    return [i for i in range(lo, hi) if mask[i]]


def _legal_max_polyphony(state, vocab, n_prompt_bars):
    """Write the step's bars, one note each, and return {window bar: legal BarLevelOnsetPolyphonyMax values}."""
    out, bar = {}, n_prompt_bars
    while True:
        state.advance(_legal(state, vocab, TT.Bar)[0])
        for tt in BAR_ATTRS:
            ids = _legal(state, vocab, tt)
            if tt == TT.BarLevelOnsetPolyphonyMax:
                out[bar] = [vocab.decode(i)[1] for i in ids]
            state.advance(ids[0])
        for tt in (TT.TimeSig, TT.NotePitch, TT.NoteDuration, TT.BarEnd):
            if tt == TT.NotePitch and not _legal(state, vocab, tt):
                tt = TT.NoteOnset
            state.advance(_legal(state, vocab, tt)[0])
        bar += 1
        if not _legal(state, vocab, TT.Bar):
            return out


@pytest.mark.parametrize("mask_mode", ["attention", "remove"])
@pytest.mark.parametrize("agent", [0, 1, 2])
@pytest.mark.parametrize("n_bars,first", [(16, 0), (16, 8), (32, 24)])
def test_bar_attributes_forced_on_their_bars(engine, n_bars, first, agent, mask_mode):
    vocab = engine._tokenizer._vocab
    wanted = {first + 1: 5, first + 3: 7}
    prompts = [
        TrackPrompt(
            id=t,
            bars=list(range(first, n_bars)) if t == agent else [],
            autoregressive=t == agent,
            bar_attributes={b: {"bar_max_polyphony": v} for b, v in wanted.items()}
            if t == agent
            else {},
        )
        for t in range(3)
    ]
    for step, state in _states(engine, _score(3, n_bars), prompts, mask_mode=mask_mode):
        legal = _legal_max_polyphony(state, vocab, first - step.start_bar)
        assert sorted(legal) == list(range(first - step.start_bar, n_bars - step.start_bar))
        for b, values in legal.items():
            value = wanted.get(b + step.start_bar)
            if value is None:
                assert len(values) > 1, f"bar {b + step.start_bar} was forced to {values}"
            else:
                assert values == [value]


def test_bar_attributes_forced_with_an_ignored_track(engine):
    prompts = [
        TrackPrompt(id=0, bars=[], ignore=True),
        TrackPrompt(
            id=1,
            bars=list(range(8, 16)),
            autoregressive=True,
            bar_attributes={9: {"bar_max_polyphony": 5}},
        ),
        TrackPrompt(id=2, bars=[]),
    ]
    ((_, state),) = _states(engine, _score(3, 16), prompts)
    legal = _legal_max_polyphony(state, engine._tokenizer._vocab, 8)
    assert legal[9] == [5]
    assert all(len(v) > 1 for b, v in legal.items() if b != 9)


def test_bar_attributes_stay_on_their_track(engine):
    """A whole track and a continued one in the same request."""
    values = {0: 5, 2: 7}
    prompts = [
        TrackPrompt(
            id=0,
            bars=list(range(16)),
            autoregressive=True,
            bar_attributes={9: {"bar_max_polyphony": 5}},
        ),
        TrackPrompt(id=1, bars=[]),
        TrackPrompt(
            id=2,
            bars=list(range(8, 16)),
            autoregressive=True,
            bar_attributes={9: {"bar_max_polyphony": 7}},
        ),
    ]
    seen = set()
    for step, state in _states(engine, _score(3, 16), prompts):
        ((agent, first), *_) = sorted(step.bars_to_generate)
        assert _legal_max_polyphony(state, engine._tokenizer._vocab, first)[9] == [values[agent]]
        seen.add(agent)
    assert seen == {0, 2}


def test_track_attributes_stay_on_their_track(engine):
    vocab = engine._tokenizer._vocab
    values = {0: 1, 1: 4}
    prompts = [
        TrackPrompt(
            id=t,
            bars=list(range(16)),
            autoregressive=True,
            attributes={} if v is None else {"min_note_duration": v},
        )
        for t, v in {**values, 2: None}.items()
    ]
    for step, state in _states(engine, _score(3, 16), prompts):
        agent = next(iter(step.bars_to_generate))[0]
        legal = [vocab.decode(i)[1] for i in _legal(state, vocab, TT.MinNoteDuration)]
        if agent in values:
            assert legal == [values[agent]]
        else:
            assert len(legal) > 1


def test_bar_time_signature_forced_on_a_continued_track(engine):
    vocab = engine._tokenizer._vocab
    prompts = [
        TrackPrompt(id=0, bars=list(range(8, 16)), autoregressive=True),
        TrackPrompt(id=1, bars=[]),
    ]
    session = engine.session(
        _score(2, 16), GenerationRequest(tracks=prompts, config=InferenceConfig(model_dim=16))
    )
    four_four = session._time_signature_index(4, 4)
    prompts[0].bar_controls = {8: {"time_signature": four_four}}
    ((_, state),) = _states(engine, _score(2, 16), prompts)
    state.advance(_legal(state, vocab, TT.Bar)[0])
    assert [vocab.decode(i)[1] for i in _legal(state, vocab, TT.TimeSig)] == [four_four]


@pytest.mark.parametrize("first", [0, 8])
def test_scoring_ignores_overrides(engine, tiny_scorer, first):
    """Scoring given tokens uses the grammar only: an override for another value must not make them impossible."""
    vocab = engine._tokenizer._vocab
    prompts = [
        TrackPrompt(id=0, bars=list(range(first, 16)), autoregressive=True),
        TrackPrompt(id=1, bars=[]),
    ]
    ((_, state),) = _states(engine, _score(2, 16), prompts)
    n = len(state.context_tokens())
    _legal_max_polyphony(state, vocab, first)
    tokens = list(state.context_tokens())[n:]
    totals = []
    for override in ({}, {first + 1: {"bar_max_polyphony": 9}}):
        prompts[0].bar_attributes = override
        request = GenerationRequest(tracks=prompts, config=InferenceConfig(model_dim=16))
        totals.append(
            tiny_scorer.session(_score(2, 16), request).score_from_tokens(tokens)["total_logp"]
        )
    assert totals[0] == totals[1] > float("-inf")
