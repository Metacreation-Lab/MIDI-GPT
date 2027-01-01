"""Every track-level attribute of the released encoders can be set on an autoregressive track: forced on a whole track,
written in the prompt of a continued one."""

from __future__ import annotations

import copy
from pathlib import Path

import midigpt._core as _core
import pytest
from conftest import make_bar, make_note

from midigpt._types import Score, Track
from midigpt.inference import GenerationRequest, InferenceConfig, TrackPrompt
from midigpt.inference.engine import InferenceEngine
from midigpt.tokenizer import Tokenizer

MODELS = Path(__file__).resolve().parents[3] / "models"


class _PromptOnlyModel:
    def max_context(self):
        return 4096


def _tokenizer(family):
    return Tokenizer(_core.EncoderConfig.from_json((MODELS / f"{family}_encoder.json").read_text()))


def _track_attributes():
    for family in ("yellow", "prism", "expressive"):
        analyzer = _tokenizer(family)._analyzer
        for name in analyzer.attribute_sizes():
            if analyzer.get(name).level == "track":
                yield family, name


@pytest.mark.parametrize("first", [0, 4])
@pytest.mark.parametrize("family,name", list(_track_attributes()))
def test_track_attribute_reaches_the_model(family, name, first):
    tok = _tokenizer(family)
    analyzer, vocab = tok._analyzer, tok._vocab
    engine = InferenceEngine(_PromptOnlyModel(), tok, analyzer)
    engine._initial_kv = ()
    attr = analyzer.get(name)
    kind = "drum" if analyzer.attribute_track_types()[name] == "drum" else "melodic"
    bars = [
        make_bar([make_note(pitch=40, onset=12 * i, dur=11) for i in range(4)]) for _ in range(8)
    ]
    score = Score(tracks=[Track(bars=bars, track_type=kind)], resolution=12)
    value = analyzer.attribute_sizes()[name] - 2
    prompt = TrackPrompt(
        id=0, bars=list(range(first, 8)), autoregressive=True, attributes={name: value}
    )
    session = engine.session(
        score, GenerationRequest(tracks=[prompt], config=InferenceConfig(model_dim=8))
    )
    _, (step,) = session._measure_plan()
    _, state, *_ = session._prepare_state(copy.deepcopy(score), step, emit_snapshot=False)

    lo, hi = vocab.range(getattr(_core.TokenType, attr.token_type))
    if first == 0:
        mask = state.logit_mask()
        ids = [i for i in range(lo, hi) if mask[i]]
    else:
        ids = [i for i in state.context_tokens() if lo <= i < hi]
    assert ids == [lo + value]
