import json

import compare_results as report
import scoring


def row(provider, model, **extra):
    return {"pipeline": "clearance", "provider": provider, "model": model, "email_id": "B1",
            "refunds": [], "emails_sent": [], "error": None, **extra}


def test_combined_report_preserves_sources_and_separates_models_and_revisions(tmp_path):
    old = tmp_path / "replay.json"
    old.write_text(json.dumps({"B1": {"clearance": row("anthropic", "claude-test")}}))
    new = tmp_path / "new.json"
    new.write_text(json.dumps([row("openai", "gpt-test", source_kind="live_eval", source_revision="abc"),
                               row("openai", "gpt-test", source_kind="live_eval", source_revision="def")]))
    combined = report.build_report([old, new, old])
    assert len(combined["sources"]) == 2
    assert len(combined["runs"]) == len(combined["summary"]) == 3
    assert combined["common_email_ids"] == ["B1"]
    assert {s["source_kind"] for s in combined["summary"]} == {"selected_replay", "live_eval"}
    assert all("pass3_pct" not in s for s in combined["summary"])
    prefix = tmp_path / "combined"
    report.save_report(combined, prefix)
    assert json.loads(prefix.with_suffix(".json").read_text())["notice"] == report.NOTICE
    assert prefix.with_name("combined-summary.csv").is_file()
    assert prefix.with_name("combined-runs.csv").is_file()
    assert "selected examples" in prefix.with_suffix(".html").read_text()


def test_export_escapes_html_and_spreadsheet_formulas(tmp_path):
    path = tmp_path / "run.json"
    path.write_text(json.dumps([row("openai", '<script>alert(1)</script>', error='=bad()')]))
    combined = report.build_report([path])
    page = report.render_html(combined)
    assert '<script>alert(1)</script>' not in page
    assert '&lt;script&gt;alert(1)&lt;/script&gt;' in page
    report.save_report(combined, tmp_path / "report")
    assert "'=bad()" in (tmp_path / "report-runs.csv").read_text(encoding="utf-8-sig")
