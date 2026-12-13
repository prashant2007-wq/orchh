"""Multimodal creative inspection tool with thread-safe disk caching."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from .llm_client import call_gemini, extract_json_object

_CACHE_LOCK = threading.Lock()


class MediaInspector:
    """Inspects image (.jpg) and video (.mp4) creatives using Gemini VLM."""

    def __init__(self, repo_root: Path, cache_path: Path, ledger_path: Path | None = None) -> None:
        self.repo_root = repo_root
        self.cache_path = cache_path
        self.ledger_path = ledger_path
        self._cache: dict[str, Any] = self._load_cache()

    def _load_cache(self) -> dict[str, Any]:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._cache, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.cache_path)

    def inspect_media(self, media_path: str, *, case_id: str | None = None) -> dict[str, Any]:
        """Return cached or freshly extracted multimodal creative analysis for a media_path."""
        if not media_path:
            return {"media_path": "", "media_type": "text_only", "summary": "Text-only ad (no visual media)."}

        norm_path = media_path.lstrip("/")
        if not norm_path.startswith("dataset/"):
            rel_path = f"dataset/{norm_path}"
        else:
            rel_path = norm_path

        with _CACHE_LOCK:
            if media_path in self._cache:
                return self._cache[media_path]

        full_path = self.repo_root / rel_path
        if not full_path.exists():
            return {
                "media_path": media_path,
                "media_type": "missing",
                "summary": f"Media file not found at {rel_path}",
            }

        ext = full_path.suffix.lower()
        if ext == ".mp4":
            prompt = (
                f"Inspect the video @{rel_path} directly (do NOT run any shell commands). Return ONLY a valid JSON object with keys:\n"
                '- "media_type": "video"\n'
                '- "duration_sec": number or null\n'
                '- "opening_scene": string describing the first 00:00-00:02\n'
                '- "timeline": array of {"timestamp": "MM:SS-MM:SS", "visual": "...", "on_screen_text": "...", "audio_or_vo": "..."}\n'
                '- "product_demo_timestamps": string or null (when the product/app/offer demo appears)\n'
                '- "cta_in_media": string or null\n'
                '- "key_observations": string (2-3 sentences on pacing, hook, clarity, and potential creative issues)\n'
            )
        else:
            prompt = (
                f"Inspect the image @{rel_path} carefully. Return ONLY a valid JSON object with keys:\n"
                '- "media_type": "image"\n'
                '- "scene_description": string (what is shown, people, objects, setting, layout)\n'
                '- "on_screen_text": string (exact visible headlines, badges, prices, disclaimers, or CTA text)\n'
                '- "cta_in_media": string or null\n'
                '- "key_observations": string (2-3 sentences on visual clarity, focal point, offer prominence, and potential creative issues)\n'
            )

        res = call_gemini(
            prompt,
            model="gemini-2.5-flash",
            role="media_inspector",
            case_id=case_id,
            ledger_path=self.ledger_path,
            cwd=self.repo_root,
        )
        try:
            parsed = extract_json_object(res.text)
        except Exception:
            parsed = {"media_type": "video" if ext == ".mp4" else "image", "raw_description": res.text}

        parsed["media_path"] = media_path
        with _CACHE_LOCK:
            self._cache[media_path] = parsed
            self._save_cache()
        return parsed
