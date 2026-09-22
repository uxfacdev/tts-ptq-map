"""Quality evaluation for a synthesis run directory."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

SR = 16000


def load_wav_16k(path: Path) -> np.ndarray:
    import librosa

    y, _ = librosa.load(str(path), sr=SR, mono=True)
    if len(y) < SR:
        y = np.pad(np.asarray(y, dtype=np.float32), (0, SR - len(y)))
    return y


_EN_NORM = None
_BASIC_NORM = None


def norm_text(s: str, lang: str) -> str:
    """Whisper-style normalization: EnglishTextNormalizer for EN (handles numerals, contractions, spellings), BasicTextNormalizer otherwise."""
    global _EN_NORM, _BASIC_NORM
    s = unicodedata.normalize("NFKC", s)
    if lang == "en":
        if _EN_NORM is None:
            from whisper_normalizer.english import EnglishTextNormalizer

            _EN_NORM = EnglishTextNormalizer()
        s = _EN_NORM(s)
    else:
        if _BASIC_NORM is None:
            from whisper_normalizer.basic import BasicTextNormalizer

            _BASIC_NORM = BasicTextNormalizer()
        s = _BASIC_NORM(s)
    return re.sub(r"\s+", " ", s).strip()


def cer_ref_hyp(ref: str, hyp: str) -> float:
    import jiwer

    r = ref.replace(" ", "")
    h = hyp.replace(" ", "")
    if not r:
        return 0.0
    return jiwer.cer(r, h)


class Evaluator:
    def __init__(self, asr_model: str, skip: set[str], device: str = "cpu",
                 asr_device: str = "cpu", asr_compute_type: str = "int8"):
        self.skip = skip
        self.device = device
        self.utmos = None
        self.asr = None
        self.sv_model = None
        self.sv_extractor = None
        self.asr_name = asr_model
        if "utmos" not in skip:
            import torch

            self.torch = torch
            print("[load] UTMOS22-strong (torch.hub tarepan/SpeechMOS)")
            self.utmos = torch.hub.load(
                "tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True
            )
            self.utmos.eval()
        if "asr" not in skip:
            from faster_whisper import WhisperModel

            print(f"[load] faster-whisper {asr_model} "
                  f"({asr_device} {asr_compute_type})")
            self.asr = WhisperModel(asr_model, device=asr_device,
                                    compute_type=asr_compute_type)
            self.asr_device = asr_device
            self.asr_compute_type = asr_compute_type
        if "sim" not in skip:
            import torch
            from transformers import AutoFeatureExtractor, WavLMForXVector

            self.torch = torch
            print("[load] WavLM-base-plus-sv x-vector")
            self.sv_extractor = AutoFeatureExtractor.from_pretrained(
                "microsoft/wavlm-base-plus-sv"
            )
            self.sv_model = WavLMForXVector.from_pretrained(
                "microsoft/wavlm-base-plus-sv"
            )
            self.sv_model.eval()

    def utmos_score(self, y: np.ndarray) -> float:
        with self.torch.no_grad():
            t = self.torch.from_numpy(y).unsqueeze(0)
            return float(self.utmos(t, SR).item())

    def transcribe(self, wav_path: Path, lang: str) -> str:
        segs, _info = self.asr.transcribe(
            str(wav_path), language=lang, beam_size=5, vad_filter=False,
            temperature=[0.0], condition_on_previous_text=False,
        )
        return " ".join(s.text.strip() for s in segs).strip()

    def xvector(self, y: np.ndarray):
        if len(y) < SR:
            y = np.pad(np.asarray(y, dtype=np.float32), (0, SR - len(y)))
        with self.torch.no_grad():
            inputs = self.sv_extractor(y, sampling_rate=SR, return_tensors="pt")
            emb = self.sv_model(**inputs).embeddings[0]
            return emb / emb.norm()

    def sim(self, y1: np.ndarray, y2: np.ndarray) -> float:
        e1, e2 = self.xvector(y1), self.xvector(y2)
        return float((e1 @ e2).item())


def mcd_dtw(y_ref: np.ndarray, y_hyp: np.ndarray) -> float:
    """MFCC-based spectral distortion with DTW alignment."""
    import librosa

    def mceps(y):
        m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=25, hop_length=256)
        return m[1:]  # drop c0 (energy)

    A, B = mceps(y_ref), mceps(y_hyp)
    D, wp = librosa.sequence.dtw(X=A, Y=B, metric="euclidean")
    path_cost = D[-1, -1] / len(wp)
    return float(10.0 / np.log(10.0) * np.sqrt(2.0) * path_cost)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rundir", required=True)
    ap.add_argument("--ref-rundir", default=None,
                    help="fp16 baseline run of the same model, for sim/mcd")
    ap.add_argument("--asr-model", default="small")
    ap.add_argument("--asr-device", default="cpu",
                    help="cpu | cuda | auto (faster-whisper device)")
    ap.add_argument("--asr-compute-type", default="int8",
                    help="int8 | int8_float16 | float16 | float32")
    ap.add_argument("--skip", default="", help="comma list of utmos,asr,sim,mcd")
    ap.add_argument("--suffix", default="",
                    help="output filename suffix, e.g. _turbo -> eval_summary_turbo.json")
    args = ap.parse_args()

    rundir = Path(args.rundir)
    skip = set(filter(None, args.skip.split(",")))
    if args.ref_rundir is None:
        skip |= {"sim", "mcd"}
    utts = [json.loads(l) for l in open(rundir / "utts.jsonl", encoding="utf-8")]

    ev = Evaluator(args.asr_model, skip, asr_device=args.asr_device,
                   asr_compute_type=args.asr_compute_type)
    t_start = time.time()
    rows = []
    for u in utts:
        wav_path = rundir / "wav" / f"{u['id']}.wav"
        row = {"id": u["id"], "lang": u["lang"]}
        y = load_wav_16k(wav_path)
        if "utmos" not in skip:
            row["utmos"] = round(ev.utmos_score(y), 4)
        if "asr" not in skip:
            hyp = ev.transcribe(wav_path, u["lang"])
            ref_n, hyp_n = norm_text(u["text"], u["lang"]), norm_text(hyp, u["lang"])
            import jiwer

            row["asr_hyp"] = hyp
            row["wer"] = round(jiwer.wer(ref_n, hyp_n), 4) if ref_n else None
            row["cer"] = round(cer_ref_hyp(ref_n, hyp_n), 4)
        if "sim" not in skip or "mcd" not in skip:
            ref_wav = Path(args.ref_rundir) / "wav" / f"{u['id']}.wav"
            if ref_wav.exists():
                y_ref = load_wav_16k(ref_wav)
                if "sim" not in skip:
                    row["sim_vs_ref"] = round(ev.sim(y_ref, y), 4)
                if "mcd" not in skip:
                    row["mcd_vs_ref"] = round(mcd_dtw(y_ref, y), 3)
        rows.append(row)
        print(f"  {row}")

    def mean(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    summary = {
        "rundir": str(rundir),
        "ref_rundir": args.ref_rundir,
        "n": len(rows),
        "asr_model": None if "asr" in skip else ev.asr_name,
        "asr_device": None if "asr" in skip else args.asr_device,
        "asr_compute_type": None if "asr" in skip else args.asr_compute_type,
        "utmos_mean": mean("utmos"),
        "wer_mean": mean("wer"),
        "cer_mean": mean("cer"),
        "sim_mean": mean("sim_vs_ref"),
        "mcd_mean": mean("mcd_vs_ref"),
        "eval_wall_s": round(time.time() - t_start, 1),
    }
    with open(rundir / f"eval_utts{args.suffix}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(rundir / f"eval_summary{args.suffix}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f"[summary] {summary}")


if __name__ == "__main__":
    main()
