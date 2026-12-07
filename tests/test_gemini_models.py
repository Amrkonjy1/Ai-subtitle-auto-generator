"""Model fallback and the error messages users see."""
import pytest
from google.genai import errors as genai_errors

from auto_subtitler.gemini_models import ModelChain, describe_error, is_quota_exhausted
from tests.fakes import gemini_error


def _server_error():
    return genai_errors.ServerError(503, {"error": {"code": 503, "message": "This model is currently experiencing high demand."}})


def _quota_error(per="PerDay"):
    return genai_errors.ClientError(429, {"error": {"code": 429, "message": f"You exceeded your current quota. quotaId: GenerateRequests{per}PerProjectPerModel"}})


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_overloaded_model_falls_through_to_the_next_one_at_once():
    chain = ModelChain(["big", "lite"], clock=Clock())
    calls = []

    def request(model):
        calls.append(model)
        if model == "big":
            raise _server_error()
        return "ok"

    assert chain.call(request) == "ok"
    assert calls == ["big", "lite"]
    # The overloaded model is skipped on the next request.
    calls.clear()
    chain.call(request)
    assert calls == ["lite"]


def test_cooled_down_model_is_tried_again_later():
    clock = Clock()
    chain = ModelChain(["big", "lite"], clock=clock)
    chain.mark_failed("big", _server_error())
    assert chain.order() == ["lite"]
    clock.now = 3600
    assert chain.order() == ["big", "lite"]


def test_bad_key_is_not_retried_on_other_models():
    chain = ModelChain(["big", "lite"], clock=Clock())
    calls = []

    def request(model):
        calls.append(model)
        raise gemini_error(403)

    with pytest.raises(genai_errors.ClientError):
        chain.call(request)
    assert calls == ["big"]


def test_missing_model_is_skipped_for_good():
    clock = Clock()
    chain = ModelChain(["gone", "lite"], clock=clock)
    chain.mark_failed("gone", gemini_error(404))
    clock.now = 10 ** 9
    assert chain.order() == ["lite"]


def test_when_every_model_fails_the_last_error_is_raised_for_the_retry_policy():
    chain = ModelChain(["big", "lite"], clock=Clock())
    with pytest.raises(genai_errors.ServerError):
        chain.call(lambda model: (_ for _ in ()).throw(_server_error()))
    # Both cooling down: the one that recovers first is still offered.
    assert len(chain.order()) == 1


def test_duplicate_and_blank_model_names_are_dropped():
    assert ModelChain(["a", " ", "a", "b"]).models == ["a", "b"]


def test_daily_quota_is_told_apart_from_a_per_minute_limit():
    assert is_quota_exhausted(_quota_error("PerDay"))
    assert not is_quota_exhausted(_quota_error("PerMinute"))
    assert "daily quota" in describe_error(_quota_error("PerDay"))
    assert "Wait a minute" in describe_error(_quota_error("PerMinute"))


def test_error_messages_name_the_real_cause():
    assert "overloaded" in describe_error(_server_error())
    assert "GEMINI_API_KEY" in describe_error(gemini_error(401))
    assert "GEMINI_MODEL" in describe_error(gemini_error(404))
