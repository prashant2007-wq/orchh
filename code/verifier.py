"""Deterministic guardrail verifier for agent campaign plans."""

from __future__ import annotations

from typing import Any


REQUIRED_KEYS = {
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
}


def verify_plan(plan: dict[str, Any], evidence_pack: dict[str, Any]) -> list[str]:
    """Return a list of constraint/schema violations; empty list means valid."""
    errors: list[str] = []
    missing = REQUIRED_KEYS - set(plan.keys())
    if missing:
        errors.append(f"Missing required top-level keys: {sorted(missing)}")
        return errors

    for list_key in (
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ):
        if not isinstance(plan[list_key], list):
            errors.append(f"{list_key} must be a JSON array, got {type(plan[list_key]).__name__}")

    if not isinstance(plan["unallocated_budget_usd"], (int, float)):
        errors.append("unallocated_budget_usd must be a number")
    if not isinstance(plan["rationale"], str) or not plan["rationale"].strip():
        errors.append("rationale must be a non-empty string")

    if errors:
        return errors

    budget = float(evidence_pack["request"]["budget_usd"])
    scope_map = {s["scope_id"]: s for s in evidence_pack["scopes"]}
    pm_map = {(m["ad_variant_id"], m["scope_id"]): m for m in evidence_pack["placement_metrics"]}
    ad_source_map = {a["ad_id"]: a["ad_source"] for a in evidence_pack.get("ads", [])}

    total_alloc = 0.0
    scope_totals: dict[str, float] = {}
    for idx, alloc in enumerate(plan["allocations_json"]):
        if not isinstance(alloc, dict):
            errors.append(f"allocations_json[{idx}] must be an object")
            continue
        ad_id = alloc.get("ad_variant_id")
        scope_obj = alloc.get("scope") or {}
        scope_id = scope_obj.get("scope_id") if isinstance(scope_obj, dict) else None
        amt = alloc.get("allocation_usd")
        if not ad_id or not scope_id or not isinstance(amt, (int, float)):
            errors.append(f"allocations_json[{idx}] missing ad_variant_id, scope.scope_id, or numeric allocation_usd")
            continue
        if amt <= 0:
            errors.append(f"allocations_json[{idx}] has non-positive allocation_usd={amt}; omit unfunded placements")
        if ad_source_map.get(ad_id) == "peer":
            errors.append(f"allocations_json[{idx}] funds PEER ad {ad_id}; only campaign ads can be funded")
        total_alloc += float(amt)

        scope = scope_map.get(scope_id)
        if not scope:
            errors.append(f"allocations_json[{idx}] references unknown scope_id={scope_id}")
            continue
        if not scope["eligible"]:
            errors.append(f"allocations_json[{idx}] funds INELIGIBLE scope_id={scope_id}")
        scope_totals[scope_id] = scope_totals.get(scope_id, 0.0) + float(amt)

        pm = pm_map.get((ad_id, scope_id))
        if pm:
            cap = pm.get("effective_max_spend_usd")
            if cap is not None and amt > cap + 1e-6:
                errors.append(
                    f"allocations_json[{idx}] ({ad_id}, {scope_id}) allocation {amt} exceeds cap {cap}"
                )
            sec = pm.get("secondary", {})
            if sec.get("meets_limit") is not True:
                errors.append(
                    f"allocations_json[{idx}] ({ad_id}, {scope_id}) secondary meets_limit is {sec.get('meets_limit')}, must be true"
                )

    for sid, stot in scope_totals.items():
        scap = scope_map[sid].get("max_spend_usd")
        if scap is not None and stot > float(scap) + 1e-6:
            errors.append(f"Aggregate allocations in {sid} (${stot}) exceed scope max_spend_usd (${scap})")

    unalloc = float(plan["unallocated_budget_usd"])
    if unalloc < -1e-6:
        errors.append(f"unallocated_budget_usd={unalloc} cannot be negative")
    if abs((total_alloc + unalloc) - budget) > 0.01:
        errors.append(
            f"Budget mismatch: sum(allocations)={total_alloc} + unallocated={unalloc} != budget={budget}"
        )

    return errors
