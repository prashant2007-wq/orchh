"""Compare sample_pred.csv against worked ground truth dataset/sample_output.csv."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    gt_path = repo_root / "dataset" / "sample_output.csv"
    pred_path = repo_root / "sample_pred.csv"

    with gt_path.open("r", encoding="utf-8") as f:
        gt = {r["case_id"]: r for r in csv.DictReader(f)}
    with pred_path.open("r", encoding="utf-8") as f:
        pred = {r["case_id"]: r for r in csv.DictReader(f)}

    exact_alloc = 0
    exact_unalloc = 0
    total = len(gt)
    mismatches = []

    for cid, g in gt.items():
        p = pred.get(cid)
        if not p:
            mismatches.append((cid, "MISSING"))
            continue

        g_alloc = {(a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"]) for a in json.loads(g["allocations_json"])}
        p_alloc = {(a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"]) for a in json.loads(p["allocations_json"])}
        if g_alloc == p_alloc:
            exact_alloc += 1
        else:
            mismatches.append((cid, f"alloc gt={g_alloc} vs pred={p_alloc}"))

        if abs(float(g["unallocated_budget_usd"]) - float(p["unallocated_budget_usd"])) < 0.01:
            exact_unalloc += 1

    print(f"Sample Accuracy: exact_alloc={exact_alloc}/{total} ({100*exact_alloc/total:.1f}%), exact_unalloc={exact_unalloc}/{total} ({100*exact_unalloc/total:.1f}%)")
    for cid, msg in mismatches[:15]:
        print(f"  DIFF {cid}: {msg}")


if __name__ == "__main__":
    main()
