"""SQLite and brief retrieval tools with strict as_of cutoff enforcement."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


class DatasetStore:
    """Read-only interface to all campaign briefs and SQLite tables."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir
        self._brief_map = self._build_brief_map()

    def _query(self, db_name: str, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        db_path = self.dataset_dir / f"{db_name}.sqlite"
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def _build_brief_map(self) -> dict[str, Path]:
        briefs_dir = self.dataset_dir / "campaign_briefs"
        mapping: dict[str, Path] = {}
        for p in briefs_dir.glob("*.md"):
            text = p.read_text(encoding="utf-8")
            for line in text.splitlines():
                if "Campaign ID" in line and "`campaign_" in line:
                    start = line.find("`campaign_") + 1
                    end = line.find("`", start)
                    if end > start:
                        mapping[line[start:end]] = p
                    break
        return mapping

    def get_campaign_brief(self, campaign_id: str) -> dict[str, Any]:
        """Retrieve the campaign brief markdown for a campaign_id."""
        path = self._brief_map.get(campaign_id)
        if not path or not path.exists():
            return {"campaign_id": campaign_id, "brief_file": None, "content": ""}
        return {
            "campaign_id": campaign_id,
            "brief_file": path.name,
            "content": path.read_text(encoding="utf-8"),
        }

    def get_case_scopes(self, case_id: str) -> list[dict[str, Any]]:
        """Retrieve all scopes (eligible and ineligible) for a case_id."""
        return self._query(
            "case_scopes",
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        )

    def get_ads_for_campaign(self, campaign_id: str) -> list[dict[str, Any]]:
        """Retrieve all campaign and peer ads for a campaign_id."""
        return self._query(
            "ads",
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_source, ad_id",
            (campaign_id,),
        )

    def get_deliveries_for_scopes(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Retrieve deliveries in the given scopes with delivery_date <= as_of."""
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        return self._query(
            "delivery_report",
            f"SELECT * FROM delivery_report WHERE scope_id IN ({placeholders}) AND delivery_date <= ? ORDER BY delivery_id",
            (*scope_ids, as_of),
        )

    def get_peer_deliveries_for_ads(self, peer_ad_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Retrieve peer ad deliveries with delivery_date <= as_of, joined with peer scope info."""
        if not peer_ad_ids:
            return []
        placeholders = ",".join("?" for _ in peer_ad_ids)
        deliveries = self._query(
            "delivery_report",
            f"SELECT * FROM delivery_report WHERE ad_id IN ({placeholders}) AND delivery_date <= ? ORDER BY delivery_id",
            (*peer_ad_ids, as_of),
        )
        scope_ids = sorted({d["scope_id"] for d in deliveries})
        scope_map: dict[str, dict[str, Any]] = {}
        if scope_ids:
            s_ph = ",".join("?" for _ in scope_ids)
            for s in self._query("case_scopes", f"SELECT * FROM case_scopes WHERE scope_id IN ({s_ph})", tuple(scope_ids)):
                scope_map[s["scope_id"]] = s
        for d in deliveries:
            d["scope_info"] = scope_map.get(d["scope_id"])
        return deliveries

    def get_outcome_reports(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Retrieve outcome/funnel reports published on or before as_of."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        return self._query(
            "outcome_reports",
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({placeholders}) AND reported_on <= ? ORDER BY delivery_id, event, reported_on DESC",
            (*delivery_ids, as_of),
        )

    def get_secondary_reports(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Retrieve secondary metric reports published on or before as_of."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        return self._query(
            "secondary_reports",
            f"SELECT * FROM secondary_reports WHERE delivery_id IN ({placeholders}) AND reported_on <= ? ORDER BY delivery_id, metric, reported_on DESC",
            (*delivery_ids, as_of),
        )

    def get_ad_limits(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Retrieve ad-level limits effective and reported on or before as_of."""
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        return self._query(
            "ad_limits",
            f"SELECT * FROM ad_limits WHERE scope_id IN ({placeholders}) AND reported_on <= ? AND effective_on <= ? ORDER BY scope_id, ad_id, effective_on DESC, reported_on DESC",
            (*scope_ids, as_of, as_of),
        )

    def get_ab_tests_for_deliveries(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Retrieve completed A/B test rows involving these deliveries reported on or before as_of."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        comp_rows = self._query(
            "ab_tests",
            f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({placeholders}) AND reported_on <= ?",
            (*delivery_ids, as_of),
        )
        comp_ids = [r["comparison_id"] for r in comp_rows]
        if not comp_ids:
            return []
        c_ph = ",".join("?" for _ in comp_ids)
        return self._query(
            "ab_tests",
            f"SELECT * FROM ab_tests WHERE comparison_id IN ({c_ph}) AND reported_on <= ? ORDER BY comparison_id, arm_id, delivery_id",
            (*comp_ids, as_of),
        )

    def get_video_segment_metrics(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Retrieve video segment metrics published on or before as_of."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        return self._query(
            "video_segment_metrics",
            f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({placeholders}) AND reported_on <= ? ORDER BY delivery_id, segment_start_ms",
            (*delivery_ids, as_of),
        )
