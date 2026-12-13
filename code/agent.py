"""Campaign Budget & Creative Review Agent."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from prompts.planner_prompt import build_batch_planner_prompt, build_planner_prompt
from tools.db_tools import DatasetStore
from tools.evidence_builder import build_evidence_pack
from tools.llm_client import call_gemini, extract_json_object
from tools.media_tool import MediaInspector
from verifier import verify_plan


class CampaignAgent:
    """Agent that retrieves evidence, plans with Gemini LLM, verifies constraints, and logs traces."""

    def __init__(
        self,
        repo_root: Path,
        *,
        model: str = "gemini-2.5-flash",
        ledger_path: Path | None = None,
        traces_dir: Path | None = None,
    ) -> None:
        self.repo_root = repo_root
        self.model = model
        self.ledger_path = ledger_path or (repo_root / "code" / "cache" / "usage_ledger.jsonl")
        self.traces_dir = traces_dir or (repo_root / "code" / "traces")
        self.empty_cwd = repo_root / "code" / "cache" / "empty_cwd"
        self.empty_cwd.mkdir(parents=True, exist_ok=True)
        self.store = DatasetStore(repo_root / "dataset")
        self.media = MediaInspector(
            repo_root,
            repo_root / "code" / "cache" / "media_index.json",
            self.ledger_path,
        )

    def run_case(self, request: dict[str, str]) -> dict[str, Any]:
        """Run the full agent pipeline for one marketing request row."""
        case_id = request["case_id"]
        t0 = time.time()

        # 1. Tool phase: retrieve all cutoff-verified evidence + media
        evidence = build_evidence_pack(request, self.store, self.media, inspect_media_files=True)

        # 2. Planning phase: invoke LLM with evidence pack
        trace_steps: list[dict[str, Any]] = [
            {
                "step": "retrieve_evidence",
                "scopes_count": len(evidence["scopes"]),
                "placement_metrics_count": len(evidence["placement_metrics"]),
                "ab_tests_count": len(evidence["ab_tests"]),
                "video_segments_count": len(evidence["video_segment_metrics"]),
            }
        ]

        plan: dict[str, Any] | None = None
        violations: list[str] = []
        for attempt in range(2):
            prompt = build_planner_prompt(evidence, repair_errors=violations if attempt > 0 else None)
            llm_res = call_gemini(
                prompt,
                model=self.model,
                role="planner" if attempt == 0 else "planner_repair",
                case_id=case_id,
                ledger_path=self.ledger_path,
                cwd=self.empty_cwd,
            )
            try:
                candidate = extract_json_object(llm_res.text)
                violations = verify_plan(candidate, evidence)
            except Exception as exc:
                candidate = {}
                violations = [f"JSON parse error: {exc}"]

            trace_steps.append(
                {
                    "step": f"llm_plan_attempt_{attempt + 1}",
                    "latency_ms": llm_res.latency_ms,
                    "models": llm_res.models,
                    "violations": violations,
                }
            )
            plan = candidate
            if not violations:
                break

        # Save per-case trace
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        trace_path = self.traces_dir / f"{case_id}.json"
        trace_path.write_text(
            json.dumps(
                {
                    "case_id": case_id,
                    "campaign_id": request["campaign_id"],
                    "as_of": request["as_of"],
                    "elapsed_ms": int((time.time() - t0) * 1000),
                    "steps": trace_steps,
                    "final_violations": violations,
                    "plan": plan,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        # Format compact single-line JSON cells for output.csv
        assert plan is not None
        return self._format_csv_row(case_id, request, plan)

    def _format_csv_row(self, case_id: str, request: dict[str, str], plan: dict[str, Any]) -> dict[str, str]:
        return {
            "case_id": case_id,
            "allocations_json": json.dumps(plan.get("allocations_json", []), separators=(",", ":"), ensure_ascii=False),
            "unallocated_budget_usd": str(plan.get("unallocated_budget_usd", request["budget_usd"])),
            "decision_metrics_json": json.dumps(plan.get("decision_metrics_json", []), separators=(",", ":"), ensure_ascii=False),
            "creative_recommendations_json": json.dumps(plan.get("creative_recommendations_json", []), separators=(",", ":"), ensure_ascii=False),
            "comparisons_json": json.dumps(plan.get("comparisons_json", []), separators=(",", ":"), ensure_ascii=False),
            "evidence_refs_json": json.dumps(plan.get("evidence_refs_json", []), separators=(",", ":"), ensure_ascii=False),
            "rationale": str(plan.get("rationale", "")).replace("\n", " ").strip(),
        }

    def run_batch(self, requests: list[dict[str, str]]) -> list[dict[str, str]]:
        """Run a batch of requests from the same campaign in one LLM call, with per-case verification & repair."""
        if len(requests) == 1:
            return [self.run_case(requests[0])]

        t0 = time.time()
        evidences = [
            build_evidence_pack(req, self.store, self.media, inspect_media_files=True)
            for req in requests
        ]
        prompt = build_batch_planner_prompt(evidences)
        llm_res = call_gemini(
            prompt,
            model=self.model,
            role="batch_planner",
            case_id=",".join(r["case_id"] for r in requests),
            ledger_path=self.ledger_path,
            cwd=self.empty_cwd,
        )

        plans_by_id: dict[str, dict[str, Any]] = {}
        try:
            obj = extract_json_object(llm_res.text)
            for p in obj.get("plans", []):
                if isinstance(p, dict) and p.get("case_id"):
                    plans_by_id[p["case_id"]] = p
        except Exception:
            pass

        out_rows: list[dict[str, str]] = []
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        for req, ev in zip(requests, evidences):
            cid = req["case_id"]
            plan = plans_by_id.get(cid)
            violations = verify_plan(plan, ev) if plan is not None else ["Missing case from batch response"]
            steps = [
                {
                    "step": "retrieve_evidence",
                    "scopes_count": len(ev["scopes"]),
                    "placement_metrics_count": len(ev["placement_metrics"]),
                    "ab_tests_count": len(ev["ab_tests"]),
                    "video_segments_count": len(ev["video_segment_metrics"]),
                },
                {
                    "step": "llm_batch_plan",
                    "latency_ms": llm_res.latency_ms,
                    "models": llm_res.models,
                    "violations": violations,
                },
            ]
            # Self-correct individually if any violation or missing case
            if violations:
                repair_prompt = build_planner_prompt(ev, repair_errors=violations)
                rep_res = call_gemini(
                    repair_prompt,
                    model=self.model,
                    role="planner_repair",
                    case_id=cid,
                    ledger_path=self.ledger_path,
                    cwd=self.empty_cwd,
                )
                try:
                    cand = extract_json_object(rep_res.text)
                    violations = verify_plan(cand, ev)
                    plan = cand
                except Exception as exc:
                    violations = [f"Repair JSON parse error: {exc}"]
                steps.append(
                    {
                        "step": "llm_plan_repair",
                        "latency_ms": rep_res.latency_ms,
                        "models": rep_res.models,
                        "violations": violations,
                    }
                )

            (self.traces_dir / f"{cid}.json").write_text(
                json.dumps(
                    {
                        "case_id": cid,
                        "campaign_id": req["campaign_id"],
                        "as_of": req["as_of"],
                        "elapsed_ms": int((time.time() - t0) * 1000),
                        "steps": steps,
                        "final_violations": violations,
                        "plan": plan,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            out_rows.append(self._format_csv_row(cid, req, plan or {}))
        return out_rows
