"""An infill step fills every target bar: after one block the only legal token opens the next."""

from __future__ import annotations

import copy

import pytest

from midigpt.inference.config import GenerationRequest, InferenceConfig, TrackPrompt
from midigpt.inference.engine import InferenceEngine


@pytest.mark.parametrize("seed", range(12))
def test_joint_infill_fills_every_bar(tiny_gpt2, ghost_tokenizer, ghost_analyzer, simple_score, seed):
    score = copy.deepcopy(simple_score)
    score.tracks = [copy.deepcopy(simple_score.tracks[0]) for _ in range(2)]
    request = GenerationRequest(
        tracks=[TrackPrompt(id=t, bars=[0]) for t in range(2)],
        config=InferenceConfig(
            model_dim=4, tracks_per_step=2, max_attempts=1, density_hard_limit=4, seed=seed
        ),
    )
    session = InferenceEngine(tiny_gpt2, ghost_tokenizer, ghost_analyzer).session(score, request)
    out = session.run()
    assert all(out.tracks[t].bars[0].notes for t in range(2))
