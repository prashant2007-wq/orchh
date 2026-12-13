"""Builds a complete, as_of-cutoff-verified Evidence Pack for a marketing request."""

from __future__ import annotations

import collections
from typing import Any

from .db_tools import DatasetStore
from .media_tool import MediaInspector


def _ms_to_mmss(ms: int) -> str:
    sec = int(round(ms / 1000.0))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def _eval_secondary(
    value: float | None,
    operator: str,
    limit_pct: float,
) -> bool | None:
    if value is None:
        return None
    if operator == "<=":
        return value <= limit_pct
    if operator == ">=":
        return value >= limit_pct
    return None


def _compute_primary(
    objective: str,
    spend_usd: float,
    qualifying_outcomes: int | None,
    outcome_status: str,
    outcome_value_usd: float | None,
    incentive_cost_usd: float | None,
) -> dict[str, Any]:
    if objective == "cost_per_outcome":
        unit = "USD"
        if outcome_status != "confirmed" or qualifying_outcomes is None:
            val = None
            status = outcome_status
        elif qualifying_outcomes == 0:
            val = None
            status = "unavailable"
        else:
            val = round(spend_usd / qualifying_outcomes, 2)
            status = "confirmed"
    elif objective == "max_confirmed_outcomes":
        unit = "count"
        if outcome_status != "confirmed" or qualifying_outcomes is None:
            val = None
            status = outcome_status
        else:
            val = int(qualifying_outcomes)
            status = "confirmed"
    elif objective == "net_value":
        unit = "USD"
        if outcome_status != "confirmed" or qualifying_outcomes is None or outcome_value_usd is None:
            val = None
            status = outcome_status if outcome_status != "confirmed" else "unavailable"
        else:
            inc = incentive_cost_usd or 0.0
            val = round(qualifying_outcomes * (outcome_value_usd - inc) - spend_usd, 2)
            status = "confirmed"
    else:
        unit = "USD"
        val = None
        status = "unavailable"

    return {"name": objective, "unit": unit, "value": val, "status": status}


def build_evidence_pack(
    request: dict[str, str],
    store: DatasetStore,
    media_inspector: MediaInspector,
    *,
    inspect_media_files: bool = True,
) -> dict[str, Any]:
    """Retrieve and compute all cutoff-verified evidence for a single case."""
    case_id = request["case_id"]
    campaign_id = request["campaign_id"]
    as_of = request["as_of"]
    objective = request["objective"]
    success_event = request["success_event"]
    outcome_val = float(request["outcome_value_usd"]) if request.get("outcome_value_usd") else None
    incentive_cost = float(request["incentive_cost_usd"]) if request.get("incentive_cost_usd") else None
    sec_metric_name = request["secondary_metric"]
    sec_op = request["secondary_operator"]
    sec_limit = float(request["secondary_limit_pct"])

    brief = store.get_campaign_brief(campaign_id)
    scopes = store.get_case_scopes(case_id)
    scope_by_id = {s["scope_id"]: s for s in scopes}
    scope_ids = [s["scope_id"] for s in scopes]

    ads = store.get_ads_for_campaign(campaign_id)
    ad_by_id = {a["ad_id"]: a for a in ads}

    deliveries = store.get_deliveries_for_scopes(scope_ids, as_of)
    delivery_ids = [d["delivery_id"] for d in deliveries]
    delivery_by_id = {d["delivery_id"]: d for d in deliveries}

    outcome_rows = store.get_outcome_reports(delivery_ids, as_of)
    secondary_rows = store.get_secondary_reports(delivery_ids, as_of)
    ad_limit_rows = store.get_ad_limits(scope_ids, as_of)
    ab_rows = store.get_ab_tests_for_deliveries(delivery_ids, as_of)
    video_seg_rows = store.get_video_segment_metrics(delivery_ids, as_of)

    # Latest outcome report per (delivery_id, event)
    latest_outcome: dict[tuple[str, str], dict[str, Any]] = {}
    for row in outcome_rows:
        key = (row["delivery_id"], row["event"])
        if key not in latest_outcome:
            latest_outcome[key] = row

    # Latest secondary report per (delivery_id, metric)
    latest_secondary: dict[tuple[str, str], dict[str, Any]] = {}
    for row in secondary_rows:
        key = (row["delivery_id"], row["metric"])
        if key not in latest_secondary:
            latest_secondary[key] = row

    # Latest ad limit per (scope_id, ad_id)
    latest_ad_limit: dict[tuple[str, str], dict[str, Any]] = {}
    for row in ad_limit_rows:
        key = (row["scope_id"], row["ad_id"])
        if key not in latest_ad_limit:
            latest_ad_limit[key] = row

    # Group deliveries by (ad_id, scope_id)
    grouped_deliveries: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for d in deliveries:
        grouped_deliveries[(d["ad_id"], d["scope_id"])].append(d)

    # Build exact computed metrics per (ad_id, scope_id)
    placement_metrics: list[dict[str, Any]] = []
    for (ad_id, scope_id), dlist in sorted(grouped_deliveries.items()):
        scope = scope_by_id[scope_id]
        total_spend = round(sum(float(d["spend_usd"]) for d in dlist), 2)
        total_impr = sum(int(d["impressions"]) for d in dlist)
        total_clicks = sum(int(d["clicks"]) for d in dlist)

        # Primary outcome matching success_event (or stage == 'outcome')
        outcome_reports_used = []
        qual_sum = 0
        has_pending_outcome = False
        has_missing_outcome = False
        settles_on_outcome = None
        for d in dlist:
            did = d["delivery_id"]
            rep = latest_outcome.get((did, success_event))
            if rep is None:
                # fallback: any stage == 'outcome' report for this delivery
                for (r_did, r_ev), r_obj in latest_outcome.items():
                    if r_did == did and r_obj["stage"] == "outcome":
                        rep = r_obj
                        break
            if rep is None:
                has_missing_outcome = True
            else:
                outcome_reports_used.append(rep)
                if rep["count"] is None:
                    has_pending_outcome = True
                    settles_on_outcome = rep.get("settles_on")
                else:
                    qual_sum += int(rep["count"])

        if has_pending_outcome:
            out_status = "pending"
            qual_outcomes = None
        elif has_missing_outcome or not outcome_reports_used:
            out_status = "unavailable"
            qual_outcomes = None
        else:
            out_status = "confirmed"
            qual_outcomes = qual_sum

        primary = _compute_primary(
            objective, total_spend, qual_outcomes, out_status, outcome_val, incentive_cost
        )

        # Secondary metric
        sec_reports_used = []
        sec_num = 0
        sec_den = 0
        sec_pending = False
        sec_missing = False
        sec_settles_on = None
        sec_report_metric_name = sec_metric_name
        for d in dlist:
            did = d["delivery_id"]
            rep = latest_secondary.get((did, sec_metric_name))
            if rep is None:
                # fallback: any secondary report for this delivery
                for (r_did, _), r_obj in latest_secondary.items():
                    if r_did == did:
                        rep = r_obj
                        break
            if rep is None:
                sec_missing = True
            else:
                sec_reports_used.append(rep)
                sec_report_metric_name = rep["metric"]
                if rep["numerator"] is None:
                    sec_pending = True
                    sec_settles_on = rep.get("settles_on")
                else:
                    sec_num += int(rep["numerator"])
                    sec_den += int(rep["denominator"])

        if sec_pending:
            sec_status = "pending"
            sec_val = None
            meets = None
        elif sec_missing or not sec_reports_used or sec_den == 0:
            sec_status = "unavailable"
            sec_val = None
            meets = None
        else:
            sec_status = "confirmed"
            sec_val = round(100.0 * sec_num / sec_den, 2)
            meets = _eval_secondary(sec_val, sec_op, sec_limit)

        ad_lim = latest_ad_limit.get((scope_id, ad_id))
        scope_cap = scope.get("max_spend_usd")
        ad_cap = ad_lim.get("max_spend_usd") if ad_lim else None
        caps = [c for c in (scope_cap, ad_cap) if c is not None]
        effective_max_spend = min(caps) if caps else None

        placement_metrics.append(
            {
                "ad_variant_id": ad_id,
                "scope_id": scope_id,
                "eligible": bool(scope["eligible"]),
                "scope_summary": {
                    "country": scope["country"],
                    "region": scope["region"],
                    "audience": scope["audience"],
                    "platform": scope["platform"],
                    "channel": scope["channel"],
                    "os": scope["os"],
                    "language": scope["language"],
                    "scope_max_spend_usd": scope_cap,
                },
                "ad_limit": ad_lim,
                "effective_max_spend_usd": effective_max_spend,
                "delivery_ids": [d["delivery_id"] for d in dlist],
                "spend_usd": total_spend,
                "impressions": total_impr,
                "clicks": total_clicks,
                "qualifying_outcomes": qual_outcomes,
                "outcome_settles_on": settles_on_outcome,
                "primary": primary,
                "secondary": {
                    "name": sec_report_metric_name,
                    "requested_name": sec_metric_name,
                    "unit": "percent",
                    "value": sec_val,
                    "numerator": sec_num if sec_status == "confirmed" else None,
                    "denominator": sec_den if sec_status == "confirmed" else None,
                    "status": sec_status,
                    "settles_on": sec_settles_on,
                    "operator": sec_op,
                    "limit": sec_limit,
                    "meets_limit": meets,
                },
                "outcome_report_ids": [r["report_id"] for r in outcome_reports_used],
                "secondary_report_ids": [r["report_id"] for r in sec_reports_used],
            }
        )

    # Aggregate A/B tests
    ab_tests_summary: list[dict[str, Any]] = []
    by_comp: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in ab_rows:
        by_comp[row["comparison_id"]].append(row)
    for comp_id, rows in sorted(by_comp.items()):
        arms: dict[str, dict[str, Any]] = {}
        for r in rows:
            aid = r["arm_id"]
            if aid not in arms:
                arms[aid] = {
                    "arm_id": aid,
                    "delivery_ids": [],
                    "ad_ids": set(),
                    "scope_ids": set(),
                    "spend_usd": 0.0,
                    "qualifying_outcomes": 0,
                    "outcome_pending": False,
                    "sec_num": 0,
                    "sec_den": 0,
                    "sec_pending": False,
                }
            did = r["delivery_id"]
            arms[aid]["delivery_ids"].append(did)
            d = delivery_by_id.get(did)
            if d:
                arms[aid]["ad_ids"].add(d["ad_id"])
                arms[aid]["scope_ids"].add(d["scope_id"])
                arms[aid]["spend_usd"] += float(d["spend_usd"])
            out_r = latest_outcome.get((did, success_event))
            if out_r:
                if out_r["count"] is None:
                    arms[aid]["outcome_pending"] = True
                else:
                    arms[aid]["qualifying_outcomes"] += int(out_r["count"])
            sec_r = latest_secondary.get((did, sec_metric_name))
            if sec_r is None:
                for (r_did, _), r_obj in latest_secondary.items():
                    if r_did == did:
                        sec_r = r_obj
                        break
            if sec_r:
                if sec_r["numerator"] is None:
                    arms[aid]["sec_pending"] = True
                else:
                    arms[aid]["sec_num"] += int(sec_r["numerator"])
                    arms[aid]["sec_den"] += int(sec_r["denominator"])

        arms_out = []
        for aid, ainfo in sorted(arms.items()):
            q_out = None if ainfo["outcome_pending"] else ainfo["qualifying_outcomes"]
            prim = _compute_primary(
                objective,
                round(ainfo["spend_usd"], 2),
                q_out,
                "pending" if ainfo["outcome_pending"] else "confirmed",
                outcome_val,
                incentive_cost,
            )
            sec_v = (
                None
                if (ainfo["sec_pending"] or ainfo["sec_den"] == 0)
                else round(100.0 * ainfo["sec_num"] / ainfo["sec_den"], 2)
            )
            arms_out.append(
                {
                    "arm_id": aid,
                    "delivery_ids": ainfo["delivery_ids"],
                    "ad_ids": sorted(ainfo["ad_ids"]),
                    "scope_ids": sorted(ainfo["scope_ids"]),
                    "spend_usd": round(ainfo["spend_usd"], 2),
                    "qualifying_outcomes": q_out,
                    "primary": prim,
                    "secondary_value_pct": sec_v,
                    "secondary_counts": f"{ainfo['sec_num']}/{ainfo['sec_den']}" if not ainfo["sec_pending"] else "pending",
                    "meets_limit": _eval_secondary(sec_v, sec_op, sec_limit),
                }
            )
        ab_tests_summary.append(
            {
                "comparison_id": comp_id,
                "changed_element": rows[0]["changed_element"],
                "held_fixed": rows[0]["held_fixed"],
                "assignment_method": rows[0]["assignment_method"],
                "reported_on": rows[0]["reported_on"],
                "arms": arms_out,
            }
        )

    # Format video segments
    video_segments = []
    for vs in video_seg_rows:
        d = delivery_by_id.get(vs["delivery_id"], {})
        ret = round(100.0 * vs["playbacks_at_end"] / vs["playbacks_at_start"], 2) if vs["playbacks_at_start"] > 0 else 0.0
        video_segments.append(
            {
                "segment_report_id": vs["segment_report_id"],
                "delivery_id": vs["delivery_id"],
                "ad_id": d.get("ad_id"),
                "scope_id": d.get("scope_id"),
                "timestamp_range": f"{_ms_to_mmss(vs['segment_start_ms'])}–{_ms_to_mmss(vs['segment_end_ms'])}",
                "playbacks_at_start": vs["playbacks_at_start"],
                "playbacks_at_end": vs["playbacks_at_end"],
                "retention_pct": ret,
                "cta_clicks": vs["cta_clicks"],
                "reported_on": vs["reported_on"],
            }
        )

    # Inspect ads & media
    relevant_ad_ids = {d["ad_id"] for d in deliveries}
    enriched_ads = []
    peer_ad_ids = []
    for a in ads:
        if a["ad_source"] == "peer":
            peer_ad_ids.append(a["ad_id"])
        # Inspect media for ads that ran in this case or peer ads
        media_info = None
        if inspect_media_files and (a["ad_id"] in relevant_ad_ids or a["ad_source"] == "peer"):
            media_info = media_inspector.inspect_media(a["media_path"], case_id=case_id)
        enriched_ads.append(
            {
                "ad_id": a["ad_id"],
                "ad_source": a["ad_source"],
                "brand": a["brand"],
                "ad_copy": a["ad_copy"],
                "cta": a["cta"],
                "media_path": a["media_path"],
                "media_analysis": media_info,
            }
        )

    peer_deliveries = store.get_peer_deliveries_for_ads(peer_ad_ids, as_of)

    # Rank eligible, confirmed, limit-passing campaign candidates by objective
    ad_source_map = {a["ad_id"]: a["ad_source"] for a in ads}
    passing = [
        m for m in placement_metrics
        if m["eligible"]
        and ad_source_map.get(m["ad_variant_id"], "campaign") == "campaign"
        and m["primary"]["status"] == "confirmed"
        and m["primary"]["value"] is not None
        and m["secondary"]["meets_limit"] is True
        and (m["effective_max_spend_usd"] is None or m["effective_max_spend_usd"] > 0)
    ]
    if objective == "cost_per_outcome":
        passing.sort(key=lambda m: (m["primary"]["value"], -float(m["qualifying_outcomes"] or 0)))
    else:
        passing.sort(key=lambda m: -float(m["primary"]["value"]))
    ranked_candidates = [
        {
            "ad_variant_id": m["ad_variant_id"],
            "scope_id": m["scope_id"],
            "primary_value": m["primary"]["value"],
            "secondary_value_pct": m["secondary"]["value"],
            "effective_max_spend_usd": m["effective_max_spend_usd"],
        }
        for m in passing
    ]

    return {
        "request": request,
        "brief": brief,
        "scopes": scopes,
        "ranked_passing_candidates": ranked_candidates,
        "placement_metrics": placement_metrics,
        "ab_tests": ab_tests_summary,
        "video_segment_metrics": video_segments,
        "ads": enriched_ads,
        "peer_deliveries": peer_deliveries,
        "funnel_reports": [r for r in outcome_rows if r["stage"] == "funnel"],
    }
