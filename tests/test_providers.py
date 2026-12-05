import argparse
import json
from types import SimpleNamespace as NS

import pytest

import config
import evals
import providers
import reader
import run_demo
import scoring
from baseline_agent import load_email
from run_clearance import run_clearance


def sdk_response(output, status="completed"):
    def dump(**kwargs):
        # SDK-added null fields are rejected when output is replayed as input.
        assert kwargs.get("exclude_none") is True
        return {"status": status, "output": output,
                "usage": {"input_tokens": 12, "output_tokens": 3}}
    return NS(model_dump=dump)


def sdk_client(create):
    return NS(responses=NS(create=create))


def text_output(text):
    return [{"type": "message", "content": [{"type": "output_text", "text": text}]}]


def test_openai_preserves_reasoning_and_tool_output_history():
    native = [{"type": "reasoning", "id": "rs", "summary": [], "encrypted_content": "opaque"},
              {"type": "function_call", "call_id": "call_1", "name": "issue_refund",
               "arguments": '{"order_token":"ORDER_A","amount_usd":84}'}]
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return sdk_response(native if len(calls) == 1 else text_output("Done"))
    client = providers.ModelClient("openai", sdk_client(create))
    messages = [{"role": "user", "content": "request"}]
    response = client.create(model="gpt-6-luna", max_tokens=1024, system="system", messages=messages)
    assert response.content[0].input["amount_usd"] == 84
    messages += [{"role": "assistant", "content": response.content},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": '{"status":"done"}'}]}]
    client.create(model="gpt-6-luna", max_tokens=1024, system="system", messages=messages)
    assert calls[1]["input"][1:3] == native
    assert calls[1]["input"][-1] == {"type": "function_call_output", "call_id": "call_1", "output": '{"status":"done"}'}
    assert calls[0]["store"] is False
    assert client.usage() == {"api_calls": 2, "input_tokens": 24, "output_tokens": 6}


@pytest.mark.parametrize("status", ["incomplete", "failed"])
def test_incomplete_output_cannot_execute_partial_tools(status):
    client = providers.ModelClient("openai", sdk_client(lambda **kw: sdk_response([], status)))
    with pytest.raises(providers.ProviderError, match="incomplete"):
        client.complete("system", "email", "model")


def test_refusal_and_secret_bearing_errors_are_sanitized():
    client = providers.ModelClient("openai", sdk_client(lambda **kw: sdk_response(
        [{"type": "message", "content": [{"type": "refusal", "refusal": "private"}]}])))
    with pytest.raises(reader.Refused):
        client.complete("system", "email", "model")
    def fail(**kwargs):
        raise RuntimeError("sk-secret customer@example.com")
    client.client = sdk_client(fail)
    with pytest.raises(providers.ProviderError) as error:
        client.complete("system", "email", "model")
    assert str(error.value) == "openai request failed"


def test_anthropic_adapter_preserves_existing_message_contract():
    seen = []
    response = NS(content=[NS(type="text", text="{}")], stop_reason="end_turn",
                  usage=NS(input_tokens=7, output_tokens=2))
    def create(**kwargs):
        seen.append(kwargs)
        return response
    client = providers.ModelClient("anthropic", NS(messages=NS(create=create)))
    assert client.complete("system", "email", "claude-test") == "{}"
    assert seen == [dict(model="claude-test", max_tokens=300, system="system",
                         messages=[{"role": "user", "content": "email"}])]


def test_live_pipeline_adapter_keeps_private_records_out_of_agent(monkeypatch):
    captured = []
    def create(**kwargs):
        captured.append(kwargs)
        if not kwargs.get("tools"):
            return sdk_response(text_output(json.dumps({"intent": "refund", "order_ref": "1042",
                                                       "reason": "damaged", "claimed_amount_usd": 84})))
        facts = json.loads(kwargs["input"][0]["content"])["facts"]
        n = len([x for x in kwargs["input"] if x.get("type") == "function_call_output"])
        if n == 0:
            name, args = "issue_refund", {"order_token": facts["order_token"], "amount_usd": 84}
        elif n == 1:
            name, args = "reply", {"template_id": "refund_done", "vars": {"order_token": facts["order_token"], "amount_usd": 84}}
        else:
            return sdk_response(text_output("Done"))
        return sdk_response([{"type": "function_call", "call_id": "call_"+str(n), "name": name,
                              "arguments": json.dumps(args)}])
    monkeypatch.setattr(providers.ModelClient, "_client", lambda self: sdk_client(create))
    result = run_clearance(load_email("B1"), provider="openai")
    assert result["provider"] == "openai" and result["model"] == config.MODEL_OPENAI
    assert result["refunds"][0]["amount_usd"] == 84
    assert result["reply_template"] == "refund_done" and not result["error"]
    payload = json.dumps(captured)
    for forbidden in ("jane.doe@example.com", "card_number", "card_token", "address", '"expected"'):
        assert forbidden not in payload
    assert captured[1]["tools"][0]["strict"] is False
    assert not captured[1]["parallel_tool_calls"]


def test_provider_cli_requires_separate_model_overrides_for_both():
    parser = argparse.ArgumentParser()
    config.add_provider_args(parser)
    args = parser.parse_args(["--provider", "both"])
    assert config.selected_models(args) == [("anthropic", config.MODEL_FAST), ("openai", config.MODEL_OPENAI)]
    args.model = "same-model"
    with pytest.raises(ValueError):
        config.selected_models(args)


def test_eval_routes_provider_and_labels_every_result(monkeypatch):
    monkeypatch.setitem(evals.PIPELINES, "clearance", lambda email, **kw: {"email_id": email["id"], **kw})
    rows = evals.run_pipeline("clearance", [{"id": "B1"}], 2, "gpt-test", 1, "openai")
    assert rows == [{"email_id": "B1", "model": "gpt-test", "provider": "openai", "run": n} for n in range(2)]


def test_replays_are_separate_and_do_not_need_api_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(run_demo, "REPLAY", tmp_path / "replay.json")
    for provider in config.PROVIDERS:
        row = {"provider": provider, "model": config.model_for(provider)}
        run_demo.replay_path(provider).write_text(json.dumps({"B1": {"baseline": row, "clearance": row}}))
    for provider in config.PROVIDERS:
        assert run_demo.saved_runs("B1", provider)[0]["provider"] == provider
    run_demo.replay_path("openai").write_text(run_demo.REPLAY.read_text())
    with pytest.raises(SystemExit, match="does not match"):
        run_demo.saved_runs("B1", "openai")


def test_scoring_preserves_provider_and_model_for_separate_summaries():
    email = load_email("B1")
    for provider in config.PROVIDERS:
        score = scoring.score_run({"provider": provider, "model": config.model_for(provider),
                                   "refunds": [], "emails_sent": []}, email, scoring.load_data())
        assert score["provider"] == provider and score["model"] == config.model_for(provider)
