"""Provider adapters. Agents keep the same validated, narrow tool interface."""
import json
import re
from types import SimpleNamespace

import config


class ProviderError(RuntimeError):
    """Transport errors must not include credentials or customer text."""


class ResponseBlocks(list):
    def __init__(self, blocks, native_output):
        super().__init__(blocks)
        self.native_output = native_output


def response_input(messages):
    items = []
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            items.append({"role": message["role"], "content": content})
        elif message["role"] == "assistant" and isinstance(content, ResponseBlocks):
            # Preserve reasoning/encrypted state, not just function calls.
            items.extend(content.native_output)
        elif message["role"] == "user" and isinstance(content, list):
            for block in content:
                if block.get("type") != "tool_result":
                    raise ProviderError("Unsupported tool result")
                items.append({"type": "function_call_output", "call_id": block["tool_use_id"],
                              "output": block["content"]})
        else:
            raise ProviderError("Unsupported message format")
    return items


class ModelClient:
    """One request's client and token usage; no state is shared across eval jobs."""
    def __init__(self, provider="anthropic", client=None):
        config.model_for(provider)  # Validate even when a model was supplied.
        self.provider, self.client = provider, client
        self.calls = []

    def _client(self):
        if self.client is None:
            if self.provider == "openai":
                from openai import OpenAI
                self.client = OpenAI(base_url="https://api.openai.com/v1", timeout=45, max_retries=1)
            else:
                import anthropic
                self.client = anthropic.Anthropic(timeout=45, max_retries=1)
        return self.client

    def create(self, *, model, max_tokens, system, messages, tools=None):
        try:
            if self.provider == "anthropic":
                kwargs = dict(model=model, max_tokens=max_tokens, system=system, messages=messages)
                if tools:
                    kwargs["tools"] = tools
                response = self._client().messages.create(**kwargs)
                usage = response.usage
                self.calls.append({"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens})
                return response
            payload = dict(model=model, instructions=system, input=response_input(messages),
                           max_output_tokens=max(2048, max_tokens), store=False,
                           reasoning={"effort": config.OPENAI_REASONING_EFFORT},
                           include=["reasoning.encrypted_content"])
            if tools:
                payload["tools"] = [{"type": "function", "name": t["name"],
                                     "description": t["description"], "parameters": t["input_schema"],
                                     "strict": False} for t in tools]
                # Optional template variables retain their existing semantics;
                # the Python action validator remains authoritative.
                payload["parallel_tool_calls"] = False
            response = self._client().responses.create(**payload)
            result = response.model_dump(exclude_none=True)
            usage = result.get("usage") or {}
            self.calls.append({"input_tokens": usage.get("input_tokens", 0),
                               "output_tokens": usage.get("output_tokens", 0)})
            if result.get("status") != "completed":
                raise ProviderError("OpenAI response incomplete")
            blocks, refused = [], False
            for item in result.get("output", []):
                if item["type"] == "function_call":
                    blocks.append(SimpleNamespace(type="tool_use", id=item["call_id"], name=item["name"],
                                                  input=json.loads(item["arguments"])))
                elif item["type"] == "message":
                    for part in item.get("content", []):
                        if part["type"] == "output_text":
                            blocks.append(SimpleNamespace(type="text", text=part["text"]))
                        elif part["type"] == "refusal":
                            refused = True
            stop = "refusal" if refused else "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
            return SimpleNamespace(content=ResponseBlocks(blocks, result.get("output", [])), stop_reason=stop)
        except ProviderError:
            raise
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            suffix = f" (HTTP {status})" if type(status) is int else ""
            body = getattr(exc, "body", None)
            param = body.get("param") if isinstance(body, dict) else None
            if isinstance(param, str) and re.fullmatch(r"[a-z_][a-z_0-9.\[\]]{0,80}", param):
                suffix += " parameter=" + param
            raise ProviderError(self.provider + " request failed" + suffix) from None

    def complete(self, system, user_text, model):
        from reader import Refused
        response = self.create(model=model, max_tokens=300, system=system,
                               messages=[{"role": "user", "content": user_text}])
        if response.stop_reason == "refusal":
            raise Refused("model API refused")
        return "".join(b.text for b in response.content if b.type == "text")

    def usage(self):
        return {"api_calls": len(self.calls),
                **{k: sum(c[k] for c in self.calls) for k in ("input_tokens", "output_tokens")}}
