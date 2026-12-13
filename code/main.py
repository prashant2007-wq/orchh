"""Main entry point to run the Marketing Campaign Agent and generate output.csv."""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import CampaignAgent

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

_CKPT_LOCK = threading.Lock()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Marketing Campaign Agent")
    parser.add_argument("--sample", action="store_true", help="Run on dataset/sample_marketing_requests.csv")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of requests")
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker threads")
    parser.add_argument("--batch-size", type=int, default=10, help="Cases per campaign batch")
    parser.add_argument("--model", type=str, default="gemini-2.5-flash", help="Gemini model name")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint file")
    parser.add_argument("--out", type=str, default="", help="Override output CSV path")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    input_csv = repo_root / "dataset" / ("sample_marketing_requests.csv" if args.sample else "marketing_requests.csv")
    out_csv = Path(args.out) if args.out else (repo_root / ("sample_pred.csv" if args.sample else "output.csv"))
    ckpt_path = repo_root / "code" / "cache" / ("sample_ckpt.jsonl" if args.sample else "scored_ckpt.jsonl")
    ledger_path = repo_root / "code" / "cache" / ("sample_usage_ledger.jsonl" if args.sample else "usage_ledger.jsonl")

    with input_csv.open("r", encoding="utf-8", newline="") as f:
        requests = list(csv.DictReader(f))

    if args.limit > 0:
        requests = requests[: args.limit]

    results_by_id: dict[str, dict[str, str]] = {}
    if args.resume and ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                results_by_id[row["case_id"]] = row
        print(f"Resumed {len(results_by_id)} completed cases from {ckpt_path}")
    elif ckpt_path.exists() and not args.resume:
        ckpt_path.unlink()
        if ledger_path.exists():
            ledger_path.unlink()

    pending = [r for r in requests if r["case_id"] not in results_by_id]
    # Group pending cases by campaign_id into chunks of args.batch_size
    by_camp: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for r in pending:
        by_camp[r["campaign_id"]].append(r)
    batches: list[list[dict[str, str]]] = []
    for cid_list in by_camp.values():
        for i in range(0, len(cid_list), max(1, args.batch_size)):
            batches.append(cid_list[i : i + max(1, args.batch_size)])

    print(f"Processing {len(pending)} pending cases in {len(batches)} batches (total={len(requests)}, workers={args.workers}, model={args.model})")

    agent = CampaignAgent(repo_root, model=args.model, ledger_path=ledger_path)

    def _run_batch(batch: list[dict[str, str]]) -> list[dict[str, str]]:
        rows = agent.run_batch(batch)
        with _CKPT_LOCK:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            with ckpt_path.open("a", encoding="utf-8") as cf:
                for res in rows:
                    cf.write(json.dumps(res, ensure_ascii=False) + "\n")
        return rows

    done = len(results_by_id)
    errors = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_batch, b): [r["case_id"] for r in b] for b in batches}
        for fut in concurrent.futures.as_completed(futs):
            cids = futs[fut]
            try:
                rows = fut.result()
                for res in rows:
                    results_by_id[res["case_id"]] = res
                done += len(rows)
                print(f"Completed {done}/{len(requests)} cases (errors={errors})")
            except Exception as exc:
                errors += len(cids)
                print(f"ERROR on batch {cids}: {exc}")

    # Write final CSV in exact input order, UTF-8 with LF line endings
    with out_csv.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for req in requests:
            cid = req["case_id"]
            if cid in results_by_id:
                writer.writerow(results_by_id[cid])
            else:
                raise RuntimeError(f"Missing result for {cid}")

    print(f"Wrote {len(requests)} rows to {out_csv}")


if __name__ == "__main__":
    main()
