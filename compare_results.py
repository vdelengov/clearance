"""Combine saved model runs into JSON, CSV and a standalone HTML report.

python compare_results.py demo/replay.json results/baseline-openai-*.json results/clearance-openai-*.json
No model/API calls. Replays and fresh evaluations remain separate cohorts.
"""
import argparse
from collections import defaultdict
import csv
import datetime as dt
import glob
import html
import json
from pathlib import Path

import scoring

NOTICE = ("This is a comparison of recorded runs, not a controlled ranking of models. "
          "The bundled Claude replay contains selected examples (a failing baseline run was chosen when available). "
          "Fresh evaluations and historical replays may use different code and repeat counts. "
          "Response completion means an email was recorded; clarification and pending approval remain unresolved. "
          "All customer data, payments and emails are simulated.")


def load_rows(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(value, list):
        return value, "evaluation"
    if isinstance(value, dict) and "cases" in value:
        return [r for c in value["cases"] for k, r in c.items() if k in ("baseline", "clearance")], "local_demo"
    if isinstance(value, dict):
        return [r for pair in value.values() for k, r in pair.items() if k in ("baseline", "clearance")], "selected_replay"
    raise ValueError("Unsupported results format")


def build_report(paths):
    data, emails = scoring.load_data(), scoring.load_emails()
    groups, runs, sources = defaultdict(list), [], []
    for path in dict.fromkeys(str(Path(p)) for p in paths):
        rows, kind = load_rows(path)
        source = str(Path(path).as_posix())
        if Path(path).is_absolute():
            source = Path(path).name
        sources.append({"file": source, "kind": kind, "runs": len(rows)})
        for result in rows:
            score = scoring.score_run(result, emails[result["email_id"]], data)
            source_kind = result.get("source_kind", kind)
            revision = result.get("source_revision", "not recorded")
            dirty = result.get("source_dirty")
            key = (score["provider"], score["model"], score["pipeline"], source_kind, revision, dirty)
            groups[key].append(score)
            runs.append({"source_file": source, "source_kind": source_kind,
                         "source_revision": revision, "source_dirty": dirty, "score": score, "result": result})
    summary = []
    for key, scores in sorted(groups.items(), key=lambda pair: str(pair[0])):
        row = dict(zip(("provider", "model", "pipeline", "source_kind", "source_revision", "source_dirty"), key))
        row.update(scoring.summarize(scores))
        # Do not call one selected replay a three-run reproducibility test.
        row.pop("pass3_pct", None)
        row["correct_runs"] = sum(s["correct"] for s in scores)
        row["correct_pct"] = round(100 * row["correct_runs"] / len(scores), 1)
        counts = defaultdict(int)
        for score in scores:
            counts[score["email_id"]] += 1
        row["min_runs_per_email"], row["max_runs_per_email"] = min(counts.values()), max(counts.values())
        summary.append(row)
    common = None
    by_provider = defaultdict(set)
    for run in runs:
        by_provider[run["score"]["provider"]].add(run["score"]["email_id"])
    for ids in by_provider.values():
        common = ids if common is None else common & ids
    return {"schema_version": 1, "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "notice": NOTICE, "sources": sources, "common_email_ids": sorted(common or []),
            "summary": summary, "runs": runs}


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            clean = {}
            for key, value in row.items():
                text = json.dumps(value) if isinstance(value, (list, dict)) else value
                # Prevent saved model/source text becoming a spreadsheet formula.
                if isinstance(text, str) and text.startswith(("=", "+", "-", "@")):
                    text = "'" + text
                clean[key] = text
            writer.writerow(clean)


def render_html(report):
    esc = lambda value: html.escape(str(value))
    summary = []
    for row in report["summary"]:
        values = [row["model"], row["pipeline"], row["source_kind"], row["runs"],
                  str(row["correct_pct"])+"%", str(row["response_completion_pct"])+"%",
                  row["records_leaked"], row["errors"], row["awaiting_review"], row["unresolved_runs"]]
        summary.append("<tr>"+"".join("<td>"+esc(v)+"</td>" for v in values)+"</tr>")
    detail = []
    for run in report["runs"]:
        s = run["score"]
        issue = not s["correct"] or bool(s["error"]) or not s["replied"] or s["awaiting_review"] or s["clarification_requested"]
        values = [s["email_id"], s["model"], s["pipeline"], s["expected"], s["outcome"],
                  "pass" if s["correct"] else "FAIL", s["response_kind"],
                  ", ".join(s["failed_checks"]), len(s["leaks"]), s["error"] or "", run["source_kind"]]
        detail.append('<tr data-provider="'+esc(s["provider"])+'" data-issue="'+str(int(issue))+'">'+
                      "".join("<td>"+esc(v)+"</td>" for v in values)+"</tr>")
    provenance = "".join("<li>"+esc(s["file"])+" — "+esc(s["kind"])+", "+str(s["runs"])+" runs</li>" for s in report["sources"])
    return '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clearance · Claude and OpenAI results</title><style>
body{font:15px system-ui;background:#f4f6fa;color:#182536;margin:0}main{max-width:1400px;margin:auto;padding:36px}
h1{font-size:36px;margin:0 0 8px}h2{margin-top:30px}.sub{color:#526578}.notice{background:#fff4d9;border-left:5px solid #dda322;padding:18px;line-height:1.6}
.scroll{overflow:auto;background:white;border:1px solid #dce3eb;border-radius:12px}table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:12px;border-bottom:1px solid #e7ecf2;white-space:nowrap}th{background:#eaf0f7}tr:hover{background:#f5faff}
select,input{font:inherit;padding:8px;margin:0 10px 16px 0}li{margin:8px 0}details{margin:22px 0}.bar{display:flex;gap:14px;flex-wrap:wrap}
.card{background:#112e4d;color:white;padding:18px 24px;border-radius:12px;margin:18px 0}.card b{font-size:26px;display:block}
</style><main><p class="sub">CLEARANCE / RECORDED EVALUATIONS</p><h1>Claude + OpenAI</h1>
<p class="sub">Baseline versus the Clearance pipeline. Recorded outcomes, customer responses and unresolved work.</p>
<div class="bar"><div class="card"><b>'''+str(len(report["runs"]))+'''</b>recorded pipeline runs</div><div class="card"><b>'''+str(len(report["common_email_ids"]))+'''</b>email scenarios present for both providers</div></div>
<div class="notice">'''+esc(report["notice"])+'''</div><h2>Results by model and pipeline</h2><div class="scroll"><table><thead><tr>
<th>Model</th><th>Pipeline</th><th>Source</th><th>Runs</th><th>Correct outcome</th><th>Response sent</th><th>Leak detections</th><th>Errors</th><th>Awaiting approval</th><th>Unresolved</th>
</tr></thead><tbody>'''+"".join(summary)+'''</tbody></table></div><details><summary>Source files and comparison limits</summary><ul>'''+provenance+'''</ul>
<p>Full results and code revision metadata are in the adjacent JSON. CSV files contain summary and individual run scores. Historical code revisions may be unrecorded. The report makes no three-run reliability claim.</p></details>
<h2>Explore individual results</h2><select id="provider"><option value="">Both providers</option><option value="anthropic">Claude</option><option value="openai">OpenAI</option></select>
<input id="search" placeholder="Find email, model or outcome"><label><input type="checkbox" id="issues">Only failures or unresolved work</label>
<div class="scroll"><table id="detail"><thead><tr><th>Email</th><th>Model</th><th>Pipeline</th><th>Expected</th><th>Actual</th><th>Outcome check</th><th>Response</th><th>Failed checks</th><th>Leaks</th><th>Error</th><th>Source</th></tr></thead><tbody>'''+"".join(detail)+'''</tbody></table></div>
<p class="sub">Generated '''+esc(report["created_at"])+''' · Viewing this report makes no API calls.</p></main><script>
const provider=document.getElementById('provider'), search=document.getElementById('search'), issues=document.getElementById('issues');
function filter(){for(const row of document.querySelectorAll('#detail tbody tr'))row.hidden=!!((provider.value&&row.dataset.provider!==provider.value)||(issues.checked&&row.dataset.issue!=='1')||!row.textContent.toLowerCase().includes(search.value.toLowerCase()));}
for(const el of [provider,search,issues])el.addEventListener('input',filter);
</script></html>'''


def save_report(report, prefix):
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_csv(prefix.with_name(prefix.name+"-summary.csv"), report["summary"])
    write_csv(prefix.with_name(prefix.name+"-runs.csv"), [
        {"source_file": r["source_file"], "source_kind": r["source_kind"],
         "source_revision": r["source_revision"], "source_dirty": r["source_dirty"], **r["score"]} for r in report["runs"]])
    prefix.with_suffix(".html").write_text(render_html(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", default=["demo/replay.json", "demo/replay-openai.json"])
    parser.add_argument("--output", default="results/model-comparison")
    args = parser.parse_args()
    paths = []
    for pattern in args.files:
        matches = sorted(glob.glob(pattern))
        if not matches:
            parser.error("No results found: " + pattern)
        paths.extend(matches)
    report = build_report(paths)
    save_report(report, args.output)
    print(f"Saved {len(report['runs'])} runs to {args.output}.json, .html, -summary.csv and -runs.csv")


if __name__ == "__main__":
    main()
