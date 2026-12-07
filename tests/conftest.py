import os
import sys

# Tests import the app modules directly from the repository root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest


@pytest.fixture(autouse=True)
def _no_disk_cache(monkeypatch):
    """Tests must never read or write the user's real .cache folder."""
    from auto_subtitler import cache
    monkeypatch.setattr(cache.default_cache, "enabled", False)


@pytest.fixture(autouse=True)
def _single_model_chain(monkeypatch):
    """
    One model and fresh cooldowns per test, so a scripted FakeGemini answer is
    never consumed by a fallback model and no test inherits another's state.
    Tests of the fallback itself build their own chain.
    """
    from auto_subtitler import translator
    from auto_subtitler.gemini_models import ModelChain
    monkeypatch.setattr(translator, "MODEL_CHAIN", ModelChain(["test-model"]))
    # The proofreading pass makes one extra call per batch; tests that are not
    # about it script only the translation calls. Its own tests opt in.
    monkeypatch.setattr(translator, "PROOFREAD", False)
