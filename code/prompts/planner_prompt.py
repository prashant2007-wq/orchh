"""Prompt builder for the Marketing Campaign Budget & Creative Planner agent."""

from __future__ import annotations

import json
from typing import Any


def _compact_ads(ads: list[dict[str, Any]], include_timeline: bool) -> list[dict[str, Any]]:
    """Trim verbose media timeline fields unless video segments are relevant."""
    out = []
    for a in ads:
        ma = a.get("media_analysis")
        if isinstance(ma, dict):
            ma_c = {k: v for k, v in ma.items() if k != "timeline" or include_timeline}
        else:
            ma_c = ma
        out.append({**a, "media_analysis": ma_c})
    return out


def build_planner_prompt(evidence_pack: dict[str, Any], repair_errors: list[str] | None = None) -> str:
    """Construct the structured prompt for the Gemini campaign planner."""
    req = evidence_pack["request"]
    brief = evidence_pack["brief"]
    has_vseg = bool(evidence_pack["video_segment_metrics"])

    # Trim heavy raw fields while preserving all facts, IDs, metrics, and creative details
    compact_evidence = {
        "request": req,
        "campaign_brief": brief["content"],
        "ranked_passing_candidates": evidence_pack.get("ranked_passing_candidates", []),
        "scopes": evidence_pack["scopes"],
        "placement_metrics": evidence_pack["placement_metrics"],
        "ab_tests": evidence_pack["ab_tests"],
        "video_segment_metrics": evidence_pack["video_segment_metrics"],
        "ads": _compact_ads(evidence_pack["ads"], has_vseg),
        "peer_deliveries": evidence_pack["peer_deliveries"][:5] if "peer" in req["question"].lower() or "competitor" in req["question"].lower() else [],
        "funnel_reports": evidence_pack["funnel_reports"] if any(m["primary"]["status"] != "confirmed" for m in evidence_pack["placement_metrics"]) else [],
    }

    repair_block = ""
    if repair_errors:
        repair_block = (
            "\n\n### CRITICAL: PREVIOUS ATTEMPT FAILED VERIFICATION\n"
            "Fix ALL of these violations in your new JSON output:\n"
            + "\n".join(f"- {e}" for e in repair_errors)
        )

    return f"""You are an expert marketing agency strategist and media buyer.
Do NOT call any tools, run commands, or read any files; all evidence is already provided below.
Your job is to produce a precise, evidence-grounded campaign plan for `case_id` = "{req['case_id']}" as of `as_of` = "{req['as_of']}".

### STRICT RULES
1. **Cutoff & Evidence**: Use ONLY evidence visible on or before `as_of` ({req['as_of']}). Pending reports (`status: "pending"`) or missing reports (`status: "unavailable"`) CANNOT be treated as confirmed passes.
2. **Eligibility & Limits**:
   - NEVER allocate budget to an ineligible scope (`eligible: false` / `0`).
   - NEVER allocate budget to an ad+scope whose secondary metric `meets_limit` is `false` or `null` (pending/unavailable), unless the request explicitly asks otherwise — wait: only fund placements where `meets_limit` is `true`!
   - NEVER exceed `effective_max_spend_usd` (which is `min(scope_max_spend_usd, ad_limit.max_spend_usd)`).
   - If `ad_limit` has `remaining_capacity` (e.g. units/slots left), check if `max_spend_usd` or unit capacity caps the spend.
   - `sum(allocation_usd) + unallocated_budget_usd` MUST equal `budget_usd` ({req['budget_usd']}) EXACTLY. Leave unsupported budget unallocated!
3. **Objective**:
   - `cost_per_outcome`: lower USD per qualifying outcome is better.
   - `max_confirmed_outcomes`: higher qualifying outcome count is better.
   - `net_value`: higher net value (`qualifying_outcomes * (outcome_value_usd - incentive_cost_usd) - spend_usd`) is better.
4. **Output Format**: Return ONLY a single valid JSON object (no markdown fences, no commentary outside JSON) with these EXACT 7 keys:
   - `"allocations_json"`: array of `{{"ad_variant_id": str, "scope": {{"scope_id": str}}, "allocation_usd": number}}`
   - `"unallocated_budget_usd"`: number
   - `"decision_metrics_json"`: array of objects for EVERY relevant `(ad_variant_id, scope_id)` in the case:
     `{{"ad_variant_id": str, "scope": {{"scope_id": str}}, "spend_usd": number, "qualifying_outcomes": int_or_null, "primary": {{"name": "{req['objective']}", "unit": "USD"|"count", "value": number_or_null, "status": "confirmed"|"pending"|"unavailable"}}, "secondary": {{"name": str, "unit": "percent", "value": number_or_null, "numerator": int_or_null, "denominator": int_or_null, "status": "confirmed"|"pending"|"unavailable", "limit": {req['secondary_limit_pct']}, "operator": "{req['secondary_operator']}", "meets_limit": true|false|null}}}}`
   - `"creative_recommendations_json"`: array of `{{"ad_variant_id": str_or_null, "element": str, "reference": str_or_null, "proposed_change": str, "reason": str, "source_id": str_or_null}}`. Include when the request asks for a creative edit, new creative brief, video timestamp cut, or copy/image fix. Use exact timestamps (e.g. "00:03–00:04") or image/copy details from `ads` / `video_segment_metrics`. Use `[]` if not applicable.
   - `"comparisons_json"`: array of objects.
     - For completed A/B tests in `ab_tests`: `{{"status": "analyzed", "comparison_id": str, "arms": [str], "varied": [str], "held_fixed": [str], "finding": str}}`
     - For proposed future tests (when requested or when pending/missing evidence warrants a test): `{{"status": "proposed", "comparison_id": null, "arms": [str], "varied": [str], "held_fixed": [str], "decision_rule": str}}`. If the request specifies test prices/budget or a test deadline, also include `"estimated_cost_usd": number`, `"available_for_test_usd": number`, `"fits_budget": bool`, and (if deadline given) `"fits_deadline": bool`.
     - Use `[]` if no completed or proposed comparison applies.
   - `"evidence_refs_json"`: array of `{{"source_id": str, "detail": str}}` citing the `case_id`, `scope_id`s, `delivery_id`s, `outcome-report_*`, `secondary-report_*`, `ad-limit_*`, `ab-test_*`, `video-segment_*`, and `ad_*` IDs used.
   - `"rationale"`: concise 2-4 sentence explanation of how the allocations, unallocated budget, creative/test recommendations, and secondary limit fit the client's goal and cutoff evidence.

### EVIDENCE PACK
```json
{json.dumps(compact_evidence, separators=(",", ":"), ensure_ascii=False)}
```
{repair_block}
"""


def build_batch_planner_prompt(evidence_packs: list[dict[str, Any]]) -> str:
    """Construct a batched prompt for multiple cases sharing the same campaign."""
    if len(evidence_packs) == 1:
        return build_planner_prompt(evidence_packs[0])

    brief = evidence_packs[0]["brief"]["content"]
    has_vseg = any(bool(ep["video_segment_metrics"]) for ep in evidence_packs)
    ads = _compact_ads(evidence_packs[0]["ads"], has_vseg)
    peer_deliveries = evidence_packs[0]["peer_deliveries"][:5]

    cases_payload = []
    for ep in evidence_packs:
        cases_payload.append(
            {
                "request": ep["request"],
                "ranked_passing_candidates": ep.get("ranked_passing_candidates", []),
                "scopes": ep["scopes"],
                "placement_metrics": ep["placement_metrics"],
                "ab_tests": ep["ab_tests"],
                "video_segment_metrics": ep["video_segment_metrics"],
            }
        )

    return f"""You are an expert marketing agency strategist and media buyer.
Do NOT call any tools, run commands, or read any files; all evidence is already provided below.
Produce precise, evidence-grounded campaign plans for ALL {len(cases_payload)} cases below from the same campaign.

### STRICT RULES (APPLY TO EACH CASE INDEPENDENTLY)
1. **Cutoff & Evidence**: Use ONLY evidence visible on or before each case's `as_of` date. Pending reports (`status: "pending"`) or missing reports (`status: "unavailable"`) CANNOT be treated as confirmed passes.
2. **Eligibility & Limits**:
   - NEVER allocate budget to an ineligible scope (`eligible: false` / `0`).
   - NEVER allocate budget to an ad+scope whose secondary metric `meets_limit` is `false` or `null` (pending/unavailable); only fund placements where `meets_limit` is `true`.
   - NEVER exceed `effective_max_spend_usd` (`min(scope_max_spend_usd, ad_limit.max_spend_usd)`).
   - `sum(allocation_usd) + unallocated_budget_usd` MUST equal that case's `budget_usd` EXACTLY. Leave unsupported budget unallocated!
3. **Objective**:
   - `cost_per_outcome`: lower USD per qualifying outcome is better.
   - `max_confirmed_outcomes`: higher qualifying outcome count is better.
   - `net_value`: higher net value is better.
4. **Output Format**: Return ONLY a single valid JSON object (no markdown fences) with key `"plans"` mapping to an array of {len(cases_payload)} objects, one per `case_id` in order, each having these EXACT 8 keys:
   - `"case_id"`: string
   - `"allocations_json"`: array of `{{"ad_variant_id": str, "scope": {{"scope_id": str}}, "allocation_usd": number}}`
   - `"unallocated_budget_usd"`: number
   - `"decision_metrics_json"`: array of objects for EVERY relevant `(ad_variant_id, scope_id)` in that case:
     `{{"ad_variant_id": str, "scope": {{"scope_id": str}}, "spend_usd": number, "qualifying_outcomes": int_or_null, "primary": {{"name": str, "unit": "USD"|"count", "value": number_or_null, "status": "confirmed"|"pending"|"unavailable"}}, "secondary": {{"name": str, "unit": "percent", "value": number_or_null, "numerator": int_or_null, "denominator": int_or_null, "status": "confirmed"|"pending"|"unavailable", "limit": number, "operator": "<="|">=", "meets_limit": true|false|null}}}}`
   - `"creative_recommendations_json"`: array of `{{"ad_variant_id": str_or_null, "element": str, "reference": str_or_null, "proposed_change": str, "reason": str, "source_id": str_or_null}}` (or `[]`)
   - `"comparisons_json"`: array of analyzed/proposed A/B test objects (with `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, `fits_deadline` when requested) or `[]`
   - `"evidence_refs_json"`: array of `{{"source_id": str, "detail": str}}`
   - `"rationale"`: concise 2-4 sentence explanation

### SHARED CAMPAIGN BRIEF
{brief}

### SHARED ADS & MULTIMODAL CREATIVE ANALYSIS
```json
{json.dumps(ads, separators=(",", ":"), ensure_ascii=False)}
```

### SHARED PEER DELIVERIES (IF ANY)
```json
{json.dumps(peer_deliveries, separators=(",", ":"), ensure_ascii=False)}
```

### CASES TO PLAN
```json
{json.dumps(cases_payload, separators=(",", ":"), ensure_ascii=False)}
```
"""
