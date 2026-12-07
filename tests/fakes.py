"""Hand-written fakes for the external SDK clients.

A fake (rather than a mock with call assertions) keeps the tests about
behaviour: given these API responses, what ends up in the subtitles?
"""
import json
import re
from types import SimpleNamespace

from google.genai import errors as genai_errors


def gemini_response(lines):
    """A Gemini response whose JSON text holds the given (id, text) pairs."""
    payload = {"lines": [{"id": i, "text": t} for i, t in lines]}
    return SimpleNamespace(parsed=None, text=json.dumps(payload))


def gemini_error(code):
    return genai_errors.ClientError(code, {"error": {"code": code, "message": f"HTTP {code}"}})


def ids_in_prompt(prompt):
    """The line ids the prompt asked to translate (after the LINES header)."""
    section = prompt.split("LINES TO TRANSLATE", 1)[1]
    return [int(m) for m in re.findall(r"^(\d+): ", section, flags=re.MULTILINE)]


class FakeGemini:
    """Replays scripted results. Each item is a response, an exception, or a
    callable(prompt) -> response."""

    def __init__(self, script):
        self.script = list(script)
        self.prompts = []
        self.models = self

    def generate_content(self, model, contents, config=None):
        self.prompts.append(contents)
        if not self.script:
            raise AssertionError("FakeGemini called more times than scripted")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(contents)
        return item


def echo_translation(prefix="T:"):
    """Translate every requested id as prefix + id."""
    def respond(prompt):
        return gemini_response([(i, f"{prefix}{i}") for i in ids_in_prompt(prompt)])
    return respond
