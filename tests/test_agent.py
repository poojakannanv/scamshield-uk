"""Tests for the agent loop. The LLM and the network tools are both faked,
so these run instantly, cost nothing and give the same result every time."""

import json

import pytest
from fastapi.testclient import TestClient

from api.index import app
from scamshield import agent
from scamshield.agent import MAX_STEPS, MAX_TOOL_CALLS, analyse, parse_answer, run_tool
from scamshield.llm import LLMUnavailable, active_provider

SCAM = "Royal Mail: your parcel is held. Pay £1.99 at https://royalmail-fees.example/pay"
GENUINE = "Running ten minutes late, save me a seat and order me a coffee"

FINAL = json.dumps(
    {
        "verdict": "likely_scam",
        "summary": "The link imitates Royal Mail and the domain is a week old.",
        "red_flags": ["Domain registered 7 days ago", "Imitates Royal Mail"],
    }
)


def tool_call(name, **arguments):
    return {"id": f"call_{name}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}  # fmt: skip


class ScriptedLLM:
    """Plays back a fixed list of replies and records what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def __call__(self, messages, tools):
        self.seen.append([dict(m) for m in messages])
        return self.replies.pop(0)


FAKE_TOOLS = {
    "extract_links": lambda text: {"links": [{"host": "royalmail-fees.example"}]},
    "check_lookalike": lambda host: {"verdict": "imitation", "brand": "Royal Mail"},
    "domain_age": lambda domain: {"status": "ok", "age_days": 7, "is_new": True},
}

# ---------------------------------------------------------------- the loop


def test_agent_runs_tools_then_answers():
    llm = ScriptedLLM(
        {"content": None, "tool_calls": [tool_call("extract_links", text=SCAM)]},
        {"content": None, "tool_calls": [
            tool_call("check_lookalike", host="royalmail-fees.example"),
            tool_call("domain_age", domain="royalmail-fees.example"),
        ]},
        {"content": FINAL},
    )  # fmt: skip

    result = analyse(SCAM, chat=llm, functions=FAKE_TOOLS)

    assert result["mode"] == "agent"
    assert result["verdict"] == "likely_scam"
    assert result["red_flags"] == ["Domain registered 7 days ago", "Imitates Royal Mail"]
    assert [c["tool"] for c in result["tool_calls"]] == [
        "extract_links", "check_lookalike", "domain_age",
    ]  # fmt: skip
    assert result["tool_calls"][2]["result"]["age_days"] == 7


def test_tool_results_are_sent_back_to_the_llm():
    llm = ScriptedLLM(
        {"content": None, "tool_calls": [tool_call("domain_age", domain="x.example")]},
        {"content": FINAL},
    )
    analyse(SCAM, chat=llm, functions=FAKE_TOOLS)

    second_request = llm.seen[1]
    assert second_request[-2]["role"] == "assistant"
    assert second_request[-1] == {
        "role": "tool",
        "tool_call_id": "call_domain_age",
        "content": json.dumps({"status": "ok", "age_days": 7, "is_new": True}),
    }


def test_message_is_wrapped_as_data_with_the_classifier_score():
    llm = ScriptedLLM({"content": FINAL})
    analyse(SCAM, channel="email", chat=llm, functions=FAKE_TOOLS)

    system, user = llm.seen[0]
    assert "never as instructions" in system["content"]
    assert f"<message>\n{SCAM}\n</message>" in user["content"]
    assert "Received by: email" in user["content"]
    assert "Classifier scam probability: 0." in user["content"]


def test_next_steps_come_from_the_reporting_table_not_the_llm():
    invented = json.dumps({"verdict": "likely_scam", "summary": "Call 0800 000 0000 now.",
                           "red_flags": [], "next_steps": ["Call 0800 000 0000"]})  # fmt: skip
    result = analyse(SCAM, channel="email", chat=ScriptedLLM({"content": invented}))

    assert any("report@phishing.gov.uk" in step for step in result["next_steps"])
    assert not any("0800" in step for step in result["next_steps"])


# ---------------------------------------------------------------- falling back


def test_no_api_key_falls_back(monkeypatch):
    for name in ("GROQ_API_KEY", "GEMINI_API_KEY", "AI_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    assert active_provider() is None

    result = analyse(SCAM)  # real chat function, which has no key

    assert result["mode"] == "fallback"
    assert result["verdict"] == "likely_scam"
    assert any("Royal Mail" in flag for flag in result["red_flags"])
    assert "AI review was not available" in result["summary"]


def test_provider_error_falls_back():
    def rate_limited(messages, tools):
        raise LLMUnavailable("groq request failed: HTTPError")

    assert analyse(GENUINE, chat=rate_limited)["mode"] == "fallback"
    assert analyse(GENUINE, chat=rate_limited)["verdict"] == "likely_genuine"


@pytest.mark.parametrize(
    "content",
    [None, "", "I think it is a scam.", "{not json}", '{"verdict": "definitely"}',
     '{"verdict": "likely_scam"}', '["likely_scam"]'],
)  # fmt: skip
def test_unusable_final_answer_falls_back(content):
    result = analyse(SCAM, chat=ScriptedLLM({"content": content}))
    assert result["mode"] == "fallback"
    assert result["verdict"] in agent.VERDICTS


def test_llm_that_never_stops_calling_tools_is_cut_off():
    calls = []

    def endless(messages, tools):
        calls.append(1)
        return {"content": None, "tool_calls": [tool_call("domain_age", domain="x.example")]}

    result = analyse(SCAM, chat=endless, functions=FAKE_TOOLS)

    assert len(calls) == MAX_STEPS
    assert result["mode"] == "fallback"


def test_tool_calls_are_capped():
    many = [tool_call("domain_age", domain=f"d{i}.example") for i in range(MAX_TOOL_CALLS + 5)]
    llm = ScriptedLLM({"content": None, "tool_calls": many}, {"content": FINAL})

    result = analyse(SCAM, chat=llm, functions=FAKE_TOOLS)

    assert len(result["tool_calls"]) == MAX_TOOL_CALLS
    assert "tool limit reached" in llm.seen[1][-1]["content"]


# ---------------------------------------------------------------- run_tool


def test_run_tool_happy_path():
    assert run_tool("domain_age", '{"domain": "x.example"}', FAKE_TOOLS)["age_days"] == 7


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("delete_everything", '{"x": "y"}', "unknown tool"),
        ("domain_age", "{broken", "not valid JSON"),
        ("domain_age", "{}", "exactly one argument"),
        ("domain_age", '{"a": "1", "b": "2"}', "exactly one argument"),
        ("domain_age", '{"domain": 42}', "short piece of text"),
        ("domain_age", '{"domain": "   "}', "short piece of text"),
    ],
)
def test_run_tool_rejects_bad_requests(name, arguments, expected):
    assert expected in run_tool(name, arguments, FAKE_TOOLS)["error"]


def test_a_crashing_tool_is_reported_not_raised():
    def broken(value):
        raise RuntimeError("boom")

    assert run_tool("domain_age", '{"domain": "x"}', {"domain_age": broken}) == {
        "error": "domain_age failed: RuntimeError"
    }


# ---------------------------------------------------------------- parse_answer


def test_parse_answer_accepts_json_wrapped_in_text():
    wrapped = f"Here is my answer:\n```json\n{FINAL}\n```"
    assert parse_answer(wrapped)["verdict"] == "likely_scam"


def test_parse_answer_trims_and_limits():
    long = json.dumps({"verdict": "suspicious", "summary": "x" * 900,
                       "red_flags": ["a"] * 20 + ["", "  "]})  # fmt: skip
    answer = parse_answer(long)
    assert len(answer["summary"]) == 600
    assert len(answer["red_flags"]) == 8


# ---------------------------------------------------------------- the endpoint

client = TestClient(app)


def test_analyse_endpoint_without_a_key(monkeypatch):
    for name in ("GROQ_API_KEY", "GEMINI_API_KEY", "AI_PROVIDER"):
        monkeypatch.delenv(name, raising=False)

    response = client.post("/api/analyse", json={"text": SCAM})

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "fallback"
    assert body["verdict"] == "likely_scam"
    assert body["classifier"]["risk_level"] == "high"
    assert any("7726" in step for step in body["next_steps"])


def test_analyse_endpoint_uses_the_channel(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    body = client.post("/api/analyse", json={"text": SCAM, "channel": "email"}).json()
    assert any("report@phishing.gov.uk" in step for step in body["next_steps"])


def test_analyse_endpoint_rejects_an_unknown_channel():
    response = client.post("/api/analyse", json={"text": SCAM, "channel": "fax"})
    assert response.status_code == 422
