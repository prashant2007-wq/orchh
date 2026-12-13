"""Evaluator for the Marketing Campaign Agent: checks Evidence, Reasoning, Decision, and Token Usage."""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.db_tools import DatasetStore
from tools.evidence_builder import build_evidence_pack
from tools.llm_client import MODEL_PRICING_PER_1M
from tools.media_tool import MediaInspector
from verifier import verify_plan


def evaluate_case(
    req: dict[str, str],
    out_row: dict[str, str],
    store: DatasetStore,
    media: MediaInspector,
    trace_data: dict[str, Any] | None,
) -> dict[str, Any]:
    """Evaluate one case across Evidence, Reasoning, and Decision."""
    cid = req["case_id"]
    evidence = build_evidence_pack(req, store, media, inspect_media_files=False)

    try:
        plan = {
            "allocations_json": json.loads(out_row["allocations_json"]),
            "unallocated_budget_usd": float(out_row["unallocated_budget_usd"]),
            "decision_metrics_json": json.loads(out_row["decision_metrics_json"]),
            "creative_recommendations_json": json.loads(out_row["creative_recommendations_json"]),
            "comparisons_json": json.loads(out_row["comparisons_json"]),
            "evidence_refs_json": json.loads(out_row["evidence_refs_json"]),
            "rationale": out_row["rationale"],
        }
    except Exception as exc:
        return {
            "case_id": cid,
            "verdict": "FAIL",
            "evidence_ok": False,
            "reasoning_ok": False,
            "decision_ok": False,
            "reason": f"Malformed JSON/output: {exc}",
        }

    # 1. Decision & Constraint Check
    violations = verify_plan(plan, evidence)
    decision_ok = len(violations) == 0

    # 2. Evidence Check: citations present, cutoff respected, scopes retrieved
    refs = plan["evidence_refs_json"]
    evidence_ok = len(refs) >= 1 and any(r.get("source_id") for r in refs)
    if trace_data:
        steps = trace_data.get("steps", [])
        if not steps or steps[0].get("scopes_count", 0) == 0:
            evidence_ok = False

    # 3. Reasoning Check: decision_metrics match evidence, ab_tests/creative recs grounded
    reasoning_issues: list[str] = []
    pm_map = {(m["ad_variant_id"], m["scope_id"]): m for m in evidence["placement_metrics"]}
    for dm in plan["decision_metrics_json"]:
        ad_id = dm.get("ad_variant_id")
        sid = (dm.get("scope") or {}).get("scope_id")
        if (ad_id, sid) in pm_map:
            ref_pm = pm_map[(ad_id, sid)]
            p_val = (dm.get("primary") or {}).get("value")
            ref_p_val = ref_pm["primary"]["value"]
            if p_val is not None and ref_p_val is not None and abs(float(p_val) - float(ref_p_val)) > 0.05:
                reasoning_issues.append(f"Primary metric mismatch for ({ad_id},{sid}): {p_val} vs {ref_p_val}")
            s_val = (dm.get("secondary") or {}).get("value")
            ref_s_val = ref_pm["secondary"]["value"]
            if s_val is not None and ref_s_val is not None and abs(float(s_val) - float(ref_s_val)) > 0.05:
                reasoning_issues.append(f"Secondary metric mismatch for ({ad_id},{sid}): {s_val} vs {ref_s_val}")

    # Check if completed ab_tests in evidence were analyzed in comparisons_json
    ev_comp_ids = {c["comparison_id"] for c in evidence["ab_tests"]}
    out_comp_ids = {c.get("comparison_id") for c in plan["comparisons_json"] if c.get("status") == "analyzed"}
    if ev_comp_ids and not ev_comp_ids.issubset(out_comp_ids):
        reasoning_issues.append(f"Missing analyzed comparison(s): {sorted(ev_comp_ids - out_comp_ids)}")

    reasoning_ok = len(reasoning_issues) == 0

    if decision_ok and evidence_ok and reasoning_ok:
        verdict = "PASS"
        reason = f"All checks passed (allocations={len(plan['allocations_json'])}, unallocated=${plan['unallocated_budget_usd']}, refs={len(refs)})."
    elif decision_ok and evidence_ok:
        verdict = "WARN"
        reason = "; ".join(reasoning_issues)
    else:
        verdict = "FAIL"
        reason = "; ".join(violations + reasoning_issues) or "Evidence check failed"

    return {
        "case_id": cid,
        "verdict": verdict,
        "evidence_ok": evidence_ok,
        "reasoning_ok": reasoning_ok,
        "decision_ok": decision_ok,
        "reason": reason,
    }


def write_usage_report(ledger_path: Path, report_path: Path, num_requests: int) -> None:
    """Aggregate token usage and estimated cost from usage_ledger.jsonl."""
    by_model: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"calls": 0, "input": 0, "output": 0, "cached": 0, "thoughts": 0, "total": 0}
    )
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            for model_name, mstats in entry.get("models", {}).items():
                toks = mstats.get("tokens", {})
                reqs = mstats.get("api", {}).get("totalRequests", 1)
                by_model[model_name]["calls"] += int(reqs)
                by_model[model_name]["input"] += int(toks.get("input", 0))
                by_model[model_name]["output"] += int(toks.get("candidates", 0))
                by_model[model_name]["cached"] += int(toks.get("cached", 0))
                by_model[model_name]["thoughts"] += int(toks.get("thoughts", 0))
                by_model[model_name]["total"] += int(toks.get("total", 0))

    lines = [
        "# Token Usage and Cost Report",
        "",
        f"- **Scored requests in run:** {num_requests}",
        "- **Provider:** Google Gemini (via Gemini CLI)",
        "",
        "## Per-Model Breakdown",
        "",
        "| Model | Model Calls | Input Tokens | Output Tokens | Cached Tokens | Thought Tokens | Total Tokens | Est. Cost (USD) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    grand_calls = grand_in = grand_out = grand_cached = grand_thoughts = grand_total = 0
    grand_cost = 0.0
    for mname, s in sorted(by_model.items()):
        rates = MODEL_PRICING_PER_1M.get(mname, MODEL_PRICING_PER_1M["default"])
        non_cached_in = max(0, s["input"] - s["cached"])
        cost = (
            (non_cached_in / 1e6) * rates["input"]
            + (s["cached"] / 1e6) * rates["cached"]
            + ((s["output"] + s["thoughts"]) / 1e6) * rates["output"]
        )
        grand_calls += s["calls"]
        grand_in += s["input"]
        grand_out += s["output"]
        grand_cached += s["cached"]
        grand_thoughts += s["thoughts"]
        grand_total += s["total"]
        grand_cost += cost
        lines.append(
            f"| `{mname}` | {s['calls']:,} | {s['input']:,} | {s['output']:,} | {s['cached']:,} | {s['thoughts']:,} | {s['total']:,} | ${cost:.4f} |"
        )

    avg_tok = grand_total / num_requests if num_requests else 0.0
    avg_cost = grand_cost / num_requests if num_requests else 0.0
    lines.extend(
        [
            "",
            "## Overall Totals & Averages",
            "",
            f"- **Total model calls:** {grand_calls:,}",
            f"- **Total input tokens:** {grand_in:,}",
            f"- **Total output tokens:** {grand_out:,}",
            f"- **Total cached tokens:** {grand_cached:,}",
            f"- **Total thought tokens:** {grand_thoughts:,}",
            f"- **Total tokens:** {grand_total:,}",
            f"- **Average tokens per request:** {avg_tok:,.1f}",
            f"- **Estimated total cost (USD):** ${grand_cost:.4f}",
            f"- **Estimated cost per request (USD):** ${avg_cost:.6f}",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Campaign Agent output.csv")
    parser.add_argument("--sample", action="store_true", help="Evaluate sample_pred.csv against sample_marketing_requests.csv")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent.parent
    req_csv = repo_root / "dataset" / ("sample_marketing_requests.csv" if args.sample else "marketing_requests.csv")
    out_csv = repo_root / ("sample_pred.csv" if args.sample else "output.csv")
    ledger_path = repo_root / "code" / "cache" / ("sample_usage_ledger.jsonl" if args.sample else "usage_ledger.jsonl")
    traces_dir = repo_root / "code" / "traces"

    with req_csv.open("r", encoding="utf-8") as f:
        reqs = list(csv.DictReader(f))
    with out_csv.open("r", encoding="utf-8") as f:
        outs = {r["case_id"]: r for r in csv.DictReader(f)}

    store = DatasetStore(repo_root / "dataset")
    media = MediaInspector(repo_root, repo_root / "code" / "cache" / "media_index.json")

    results = []
    counts = collections.Counter()
    for req in reqs:
        cid = req["case_id"]
        trace_file = traces_dir / f"{cid}.json"
        trace_data = json.loads(trace_file.read_text(encoding="utf-8")) if trace_file.exists() else None
        ev = evaluate_case(req, outs[cid], store, media, trace_data)
        results.append(ev)
        counts[ev["verdict"]] += 1

    eval_md = repo_root / "code" / "evaluation" / "evaluation.md"
    lines = [
        "# Campaign Agent Evaluation Report",
        "",
        f"- **Total cases evaluated:** {len(results)}",
        f"- **PASS:** {counts['PASS']} | **WARN:** {counts['WARN']} | **FAIL:** {counts['FAIL']}",
        "",
        "| case_id | Verdict | Evidence | Reasoning | Decision | Reason |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        lines.append(
            f"| {r['case_id']} | {r['verdict']} | {'PASS' if r['evidence_ok'] else 'FAIL'} | {'PASS' if r['reasoning_ok'] else 'FAIL'} | {'PASS' if r['decision_ok'] else 'FAIL'} | {r['reason']} |"
        )
    eval_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    usage_md = repo_root / "code" / "evaluation" / "usage_report.md"
    write_usage_report(ledger_path, usage_md, len(results))
    print(f"Evaluation complete: PASS={counts['PASS']}, WARN={counts['WARN']}, FAIL={counts['FAIL']}")
    print(f"Wrote {eval_md} and {usage_md}")


if __name__ == "__main__":
    main()
