"""Pre-index all media files in dataset/media/ using Gemini multimodal VLM."""

from __future__ import annotations

import concurrent.futures
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.media_tool import MediaInspector


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    cache_path = repo_root / "code" / "cache" / "media_index.json"
    ledger_path = repo_root / "code" / "cache" / "media_usage_ledger.jsonl"
    inspector = MediaInspector(repo_root, cache_path, ledger_path)

    media_files = sorted(
        p for p in glob.glob(str(repo_root / "dataset" / "media" / "**" / "*"), recursive=True)
        if os.path.isfile(p) and Path(p).suffix.lower() in {".jpg", ".jpeg", ".png", ".mp4"}
    )
    rel_paths = [str(Path(p).relative_to(repo_root / "dataset")) for p in media_files]
    print(f"Found {len(rel_paths)} media files to index.")

    done = 0
    errors = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(inspector.inspect_media, rp, case_id="preindex"): rp for rp in rel_paths}
        for fut in concurrent.futures.as_completed(futs):
            rp = futs[fut]
            try:
                fut.result()
                done += 1
                if done % 10 == 0 or done == len(rel_paths):
                    print(f"Indexed {done}/{len(rel_paths)} media files (errors={errors})")
            except Exception as e:
                errors += 1
                print(f"ERROR indexing {rp}: {e}")


if __name__ == "__main__":
    main()
