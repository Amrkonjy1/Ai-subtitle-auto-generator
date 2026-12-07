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
