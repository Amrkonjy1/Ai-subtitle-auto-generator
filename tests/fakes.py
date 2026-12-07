"""Hand-written fakes for the external SDK clients.

A fake (rather than a mock with call assertions) keeps the tests about
behaviour: given these API responses, what ends up in the subtitles?
"""
import json
from types import SimpleNamespace

from google.genai import errors as genai_errors


def gemini_response(lines):
    """A Gemini response whose JSON text holds the given (id, text) pairs."""
    payload = {"lines": [{"id": i, "text": t} for i, t in lines]}
    return SimpleNamespace(parsed=None, text=json.dumps(payload))


def gemini_error(code):
    return genai_errors.ClientError(code, {"error": {"code": code, "message": f"HTTP {code}"}})


def lines_in_prompt(prompt):
    """The JSON line objects the prompt asked to translate."""
    section = prompt.split("LINES TO TRANSLATE:", 1)[1]
    return [json.loads(row) for row in section.splitlines() if row.startswith("{")]


def ids_in_prompt(prompt):
    return [line["id"] for line in lines_in_prompt(prompt)]


def brief_response(glossary=(("Marco", "ماركو"),)):
    payload = {
        "summary": "A cooking video.", "genre": "tutorial", "tone": "friendly, informal",
        "speakers": "one host", "glossary": [{"source": s, "target": t} for s, t in glossary],
    }
    return SimpleNamespace(parsed=None, text=json.dumps(payload, ensure_ascii=False))


class FakeGemini:
    """Replays scripted results. Each item is a response, an exception, or a
    callable(prompt) -> response."""

    def __init__(self, script):
        self.script = list(script)
        self.prompts = []
        self.configs = []
        self.models = self

    def generate_content(self, model, contents, config=None):
        self.prompts.append(contents)
        self.configs.append(config or {})
        if not self.script:
            raise AssertionError("FakeGemini called more times than scripted")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(contents)
        return item


def echo_translation(prefix="T:"):
    """Translate every requested id as prefix + id (Latin script, so use a
    Latin-script target language such as "es" in tests)."""
    def respond(prompt):
        return gemini_response([(i, f"{prefix}{i}") for i in ids_in_prompt(prompt)])
    return respond
