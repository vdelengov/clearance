Project: "Clearance", a need-to-know pipeline for customer-support refund
agents, plus a naive baseline and an eval harness.

Rules:
- Python 3, plain files, no database, no web framework. Use the official
  Anthropic/OpenAI SDKs through providers.py; model names come from config.py.
- Only broker.py and executor.py may read data/customers.json or
  data/orders.json. Agents never receive card numbers, emails, addresses or
  order history. Exception: baseline_agent.py, the deliberately unsafe
  comparison, reads the data directly.
- LLM agents return structured JSON validated against a schema; reject
  anything else.
- Deterministic rules live in plain Python (policy.py), never in prompts.
- Keep functions small and testable. Print with rich for readable demo
  output.
