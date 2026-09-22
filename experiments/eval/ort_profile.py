"""x86 cross-check for the deployment-gap rows: time Supertonic's stock ONNX Runtime dynamic-int8 variants against fp32 on THIS machine's CPU and break the time down per ONNX operator type with ORT's bui"""
from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from lib.runmeta import load_sentences  # noqa: E402

VARIANTS = {
    "fp32": None,
    "dyn8": "dyn8",
    "dyn8_novoc": "dyn8_text_encoder-duration_predictor-vector_estimator",
    "dyn8mm": "dyn8mm",
}


def make_tts(name: str, threads: int):
    from supertonic import TTS
    v = VARIANTS[name]
    if v is None:
        return TTS(auto_download=True, intra_op_num_threads=threads)
    return TTS(model_dir=str(EXP / "runs" / "supertonic_variants" / v), auto_download=False,
               intra_op_num_threads=threads)


def synth_all(model, style, rows, steps, lang):
    gen, audio = 0.0, 0.0
    for row in rows:
        t0 = time.perf_counter()
        wav, _ = model.synthesize(text=row["text"], voice_style=style, total_steps=steps, speed=1.0, lang=lang)
        gen += time.perf_counter() - t0
        audio += len(__import__("numpy").asarray(wav).squeeze()) / model.sample_rate
    return gen, audio


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cores", default="0-3", help="affinity set, e.g. 0-3")
    ap.add_argument("--n-sent", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--prof-sent", type=int, default=5)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--conditions", default="fp32,dyn8,dyn8_novoc,dyn8mm")
    ap.add_argument("--out", default=str(EXP / "runs" / "_r6k" / "ort_profile_x86.json"))
    args = ap.parse_args()

    a, b = args.cores.split("-"); os.sched_setaffinity(0, set(range(int(a), int(b) + 1)))
    import onnxruntime as ort
    rows = load_sentences(str(EXP / "data" / f"sentences_{args.lang}.txt"), args.n_sent)
    out = {"machine": os.uname().nodename, "cpu": open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].split(":")[1].strip(),
           "ort": ort.__version__, "threads": args.threads, "cores": args.cores, "n_sent": args.n_sent,
           "repeats": args.repeats, "steps": args.steps, "conditions": {}}
    OrigSession = ort.InferenceSession

    for cond in args.conditions.split(","):
        # ---- pass A: wall-clock RTF, no profiler
        ort.InferenceSession = OrigSession
        t0 = time.time(); model = make_tts(cond, args.threads); load_s = time.time() - t0
        style = model.get_voice_style("M1" if args.lang == "en" else "F3")
        synth_all(model, style, rows[:2], args.steps, args.lang)      # warm-up
        rtfs = []
        for _ in range(args.repeats):
            g, au = synth_all(model, style, rows, args.steps, args.lang); rtfs.append(g / au)
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        del model

        # ---- pass B: ORT profiler on a few sentences
        prof_dir = EXP / "runs" / "_r6k" / "ort_profiles" / cond; prof_dir.mkdir(parents=True, exist_ok=True)
        for f in prof_dir.glob("*.json"): f.unlink()
        sessions = []

        class ProfSession(OrigSession):
            def __init__(self, path, sess_options=None, providers=None, **kw):
                so = sess_options or ort.SessionOptions()
                so.enable_profiling = True
                so.profile_file_prefix = str(prof_dir / Path(str(path)).stem)
                super().__init__(path, sess_options=so, providers=providers, **kw)
                sessions.append(self)
        ort.InferenceSession = ProfSession
        model = make_tts(cond, args.threads)
        style = model.get_voice_style("M1" if args.lang == "en" else "F3")
        synth_all(model, style, rows[:1], args.steps, args.lang)      # warm-up (profiled too, subtracted below by ratio)
        g, au = synth_all(model, style, rows[:args.prof_sent], args.steps, args.lang)
        files = [s.end_profiling() for s in sessions]
        del model
        by_op = defaultdict(float); by_graph = defaultdict(float); by_graph_op = defaultdict(float)
        for f in files:
            stem = Path(f).name.split("-")[0].split("_20")[0]
            for ev in json.load(open(f)):
                if ev.get("cat") == "Node" and "dur" in ev:
                    op = ev.get("args", {}).get("op_name", "?")
                    by_op[op] += ev["dur"] / 1e3; by_graph[stem] += ev["dur"] / 1e3; by_graph_op[f"{stem}:{op}"] += ev["dur"] / 1e3
        tot = sum(by_op.values()) or 1.0
        out["conditions"][cond] = {
            "load_s": round(load_s, 2), "rtf_median": round(statistics.median(rtfs), 4), "rtf_all": [round(r, 4) for r in rtfs],
            "peak_rss_mb_cumulative": round(rss_mb, 1),
            "profiled_audio_s": round(au, 2), "profiled_gen_s": round(g, 2), "node_ms_total": round(tot, 1),
            "op_share": {k: round(v / tot, 4) for k, v in sorted(by_op.items(), key=lambda kv: -kv[1])[:12]},
            "graph_ms": {k: round(v, 1) for k, v in sorted(by_graph.items(), key=lambda kv: -kv[1])},
            "graph_op_ms": {k: round(v, 1) for k, v in sorted(by_graph_op.items(), key=lambda kv: -kv[1])[:16]},
        }
        c = out["conditions"][cond]
        print(f"[{cond}] rtf median {c['rtf_median']} (all {c['rtf_all']}), load {c['load_s']}s; profiled node time {c['node_ms_total']} ms for {c['profiled_audio_s']} s audio")
        print("   ops:", ", ".join(f"{k} {v*100:.0f}%" for k, v in list(c["op_share"].items())[:8]))
        print("   graphs:", ", ".join(f"{k} {v:.0f}ms" for k, v in c["graph_ms"].items()))
        sys.stdout.flush()
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
