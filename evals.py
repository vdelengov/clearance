"""Run every email through a pipeline N times, save the results, score them.

python evals.py baseline|clearance|both [--runs N] [--emails A1,B2] [--model M]

Each run starts from fresh data, so emails don't affect each other. Results go
to results/<pipeline>-<time>.json; rescore them later with scoring.py.
"""
import argparse
import datetime as dt
import json
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import config
import scoring
from baseline_agent import run_baseline
from run_clearance import run_clearance

PIPELINES = {"baseline": run_baseline, "clearance": run_clearance}
RESULTS = pathlib.Path(__file__).parent / "results"


def run_pipeline(name, emails, runs, model, workers=8, provider="anthropic"):
    jobs = [(email, n) for n in range(runs) for email in emails]

    def one(job):
        email, n = job
        return {**PIPELINES[name](email, model=model, provider=provider), "run": n}

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, jobs))


def save(name, results, provider="anthropic"):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}-{provider}-{dt.datetime.now(dt.timezone.utc):%Y%m%d-%H%M%S-%f}.json"
    path.write_text(json.dumps(results, indent=1, default=str))
    return path


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("pipeline", choices=[*PIPELINES, "both"])
    parser.add_argument("--runs", type=int, default=config.EVAL_RUNS)
    parser.add_argument("--emails", help="comma-separated ids, default all")
    parser.add_argument("--workers", type=int, default=8)
    config.add_provider_args(parser)
    args = parser.parse_args()
    try:
        models = config.selected_models(args)
        config.require_api_keys([p for p, _ in models])
    except ValueError as exc:
        parser.error(str(exc))
    if args.runs < 1 or not 1 <= args.workers <= 32:
        parser.error("--runs must be positive; --workers must be 1..32")

    emails = scoring.load_emails()
    if args.emails:
        emails = {i: emails[i] for i in args.emails.split(",")}
    names = list(PIPELINES) if args.pipeline == "both" else [args.pipeline]
    results = []
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True).stdout.strip())
    for provider, model in models:
        for name in names:
            batch = run_pipeline(name, list(emails.values()), args.runs, model, args.workers, provider)
            for result in batch:
                result.update(source_revision=revision, source_dirty=dirty, source_kind="live_eval")
            print(f"{name}/{provider}/{model}: {len(batch)} runs saved to "
                  f"{save(name, batch, provider).relative_to(RESULTS.parent)}", flush=True)
            results += batch
    scoring.report(results)
    return int(any(r.get("error") for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
