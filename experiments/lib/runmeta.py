"""Shared helpers for runner scripts: sentence loading, timing, meta output."""
from __future__ import annotations

import json
import platform
import resource
import time
from pathlib import Path


def load_sentences(path: str | Path, limit: int | None = None) -> list[dict]:
    """sentences file: one sentence per line; ids s000, s001, ..."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    rows = [{"id": f"s{i:03d}", "text": t} for i, t in enumerate(lines) if t.strip()]
    return rows[:limit] if limit else rows


def peak_rss_mb() -> float:
    # ru_maxrss is bytes on macOS, KB on Linux.
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(v / (1024 * 1024) if platform.system() == "Darwin" else v / 1024, 1)


class UttTimer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t0


def write_run_meta(outdir: str | Path, config: dict, utts: list[dict]) -> None:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    gen_times = [u["gen_s"] for u in utts if u.get("gen_s")]
    durs = [u["audio_s"] for u in utts if u.get("audio_s")]
    summary = {
        "n_utts": len(utts),
        "total_gen_s": round(sum(gen_times), 2),
        "total_audio_s": round(sum(durs), 2),
        "rtf_overall": round(sum(gen_times) / max(sum(durs), 1e-9), 4),
        "peak_rss_mb": peak_rss_mb(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    with open(outdir / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"config": config, "summary": summary}, f, ensure_ascii=False, indent=1)
    with open(outdir / "utts.jsonl", "w", encoding="utf-8") as f:
        for u in utts:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
    print(f"[meta] {outdir}: {summary}")
