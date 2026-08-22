from dataclasses import replace
from math import isfinite
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("lm_eval")

from muse_lm import MUSEConfig, MUSEModel
from muse_lm.data import TextTokenizer
from muse_lm.evaluation import CausalScorer
from muse_lm.harness import MUSEHarness

DOCUMENTS = [
    "The fox crossed the garden.",
    "The student selected an answer.",
    "A compact model runs locally.",
] * 4


def make_scorer() -> CausalScorer:
    tokenizer = TextTokenizer.train(DOCUMENTS, vocab_size=300)
    config = replace(MUSEConfig.tiny(), vocab_size=tokenizer.vocab_size)
    return CausalScorer(MUSEModel(config), tokenizer, torch.device("cpu"))


def test_causal_scorer_supports_harness_operations() -> None:
    scorer = make_scorer()

    score = scorer.loglikelihood("The fox", " crossed the garden.")
    rolling = scorer.loglikelihood_rolling(DOCUMENTS[0])
    generated = scorer.generate("The fox", until=["."], max_tokens=3)

    assert isfinite(score.loglikelihood)
    assert isinstance(score.greedy, bool)
    assert isfinite(rolling)
    assert isinstance(generated, str)


def test_harness_adapter_returns_expected_shapes() -> None:
    harness = MUSEHarness(make_scorer())
    likelihood_request = SimpleNamespace(args=("The fox", " crossed"))
    rolling_request = SimpleNamespace(args=(DOCUMENTS[0],))
    generation_request = SimpleNamespace(args=("The fox", {"max_gen_toks": 2, "until": ["."]}))

    likelihood = harness.loglikelihood([likelihood_request])
    rolling = harness.loglikelihood_rolling([rolling_request])
    generated = harness.generate_until([generation_request])

    assert len(likelihood) == len(rolling) == len(generated) == 1
    assert len(likelihood[0]) == 2
    assert isinstance(rolling[0], float)
    assert isinstance(generated[0], str)
