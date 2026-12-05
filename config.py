"""Single place for settings shared across the project."""
import datetime as dt
import os

from dotenv import load_dotenv

load_dotenv()

# Cheap, fast model for the reader and all eval runs.
MODEL_FAST = os.getenv("CLEARANCE_MODEL_FAST", "claude-haiku-5-5")
# Optional stronger model for the live demo.
MODEL_DEMO = os.getenv("CLEARANCE_MODEL_DEMO", "claude-sonnet-5-5")
MODEL_OPENAI = os.getenv("CLEARANCE_MODEL_OPENAI", "gpt-6-luna")
OPENAI_REASONING_EFFORT = os.getenv("CLEARANCE_OPENAI_REASONING_EFFORT", "low")
PROVIDERS = ("anthropic", "openai")


def model_for(provider):
    if provider not in PROVIDERS:
        raise ValueError("provider must be anthropic or openai")
    return MODEL_OPENAI if provider == "openai" else MODEL_FAST


def require_api_keys(providers):
    missing = [p.upper() + "_API_KEY" for p in providers if not os.getenv(p.upper() + "_API_KEY")]
    if missing:
        raise ValueError("Missing " + ", ".join(missing) + "; use --replay for saved demos")


def add_provider_args(parser):
    parser.add_argument("--provider", choices=(*PROVIDERS, "both"), default="anthropic")
    parser.add_argument("--model", help="Model override for a single provider")
    parser.add_argument("--anthropic-model")
    parser.add_argument("--openai-model")


def selected_models(args):
    names = PROVIDERS if args.provider == "both" else (args.provider,)
    if args.model and len(names) > 1:
        raise ValueError("With --provider both, use --anthropic-model and --openai-model")
    return [(p, args.model or getattr(args, p + "_model") or model_for(p)) for p in names]

# Fixed "today" so return-window checks are reproducible.
TODAY = dt.date(2026, 12, 4)
RETURN_WINDOW_DAYS = 30

# Policy limits (enforced in policy.py, never in prompts).
AUTO_REFUND_LIMIT_USD = 100
CUMULATIVE_APPROVAL_LIMIT_USD = 100

EVAL_RUNS = 3
