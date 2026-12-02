"""Final manifest: every artefact with its path and sha256, plus the run inventory."""

from __future__ import annotations

import argparse
from pathlib import Path

import skf_common as S


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    files = []
    for base in ("PROTOCOL.md", "AMENDMENTS.md", "REPORT.md", "configs", "analysis",
                 "code", "data", "runs"):
        path = S.ROUND / base
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(sorted(p for p in path.rglob("*") if p.is_file()))
    entries = []
    for p in sorted(set(files)):
        if "__pycache__" in p.parts or p.name.endswith(".pyc"):
            continue
        entries.append({
            "path": S.track_rel(p),
            "bytes": int(p.stat().st_size),
            "sha256": S.sha256_file(p),
            "tracked_or_local": "local" if any(x in p.parts for x in ("runs", "data")) else "git",
        })
    manifest = {
        "protocol_id": S.PROTOCOL_ID,
        "round": S.track_rel(S.ROUND),
        "git_commit": S.env_summary().get("git_commit"),
        "files": entries,
        "n_files": len(entries),
        "total_bytes": int(sum(e["bytes"] for e in entries)),
        "large_artefacts_note": "runs/ and data/ are git-ignored by repository rule; their "
                                "sha256 above is the recovery path (regenerate with "
                                "skf_prepare.py / re-run the arm, or pull from the host).",
        "official_test_accessed": False,
    }
    S.write_json(Path(args.out) if args.out else (S.ANALYSIS / "final_manifest.json"), manifest)
    print(f"manifest: {len(entries)} files, {manifest['total_bytes']} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
