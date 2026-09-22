"""Build the frozen EN/KO test sentence sets from FLORES-200 devtest."""
import argparse
import json
import random
import re
from pathlib import Path

MIN_LEN = {"en": 40, "ko": 20}
MAX_LEN = {"en": 140, "ko": 90}
N_SAMPLE = 200
SEED = 20260815


def clean(s: str) -> str:
    # FLORES escapes inner quotes as "" and wraps such lines in quotes (CSV style).
    s = s.strip()
    if s.startswith('"') and s.endswith('"'):
        s = s[1:-1]
    s = s.replace('""', '"')
    return s.strip()


def usable(en: str, ko: str) -> bool:
    if not (MIN_LEN["en"] <= len(en) <= MAX_LEN["en"]):
        return False
    if not (MIN_LEN["ko"] <= len(ko) <= MAX_LEN["ko"]):
        return False
    # Skip lines dominated by digits/symbols or URLs; TTS normalization noise.
    for s in (en, ko):
        if re.search(r"https?://|www\.", s):
            return False
        digits = sum(c.isdigit() for c in s)
        if digits > 0.15 * len(s):
            return False
    # Skip KO lines with long Latin runs (mixed-script reading is a separate axis).
    if re.search(r"[A-Za-z]{12,}", ko):
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flores-dir", required=True)
    ap.add_argument("--out", default=".")
    args = ap.parse_args()

    dev = Path(args.flores_dir) / "devtest"
    en_lines = (dev / "eng_Latn.devtest").read_text(encoding="utf-8").splitlines()
    ko_lines = (dev / "kor_Hang.devtest").read_text(encoding="utf-8").splitlines()
    assert len(en_lines) == len(ko_lines), "FLORES files must be parallel"

    pool = []
    for i, (en, ko) in enumerate(zip(en_lines, ko_lines)):
        en, ko = clean(en), clean(ko)
        if usable(en, ko):
            pool.append({"flores_line": i, "en": en, "ko": ko})

    rng = random.Random(SEED)
    sample = rng.sample(pool, N_SAMPLE)
    sample.sort(key=lambda r: r["flores_line"])

    out = Path(args.out)
    with open(out / "sentences_en.txt", "w", encoding="utf-8") as f_en, open(
        out / "sentences_ko.txt", "w", encoding="utf-8"
    ) as f_ko, open(out / "sentences_meta.jsonl", "w", encoding="utf-8") as f_meta:
        for j, r in enumerate(sample):
            f_en.write(r["en"] + "\n")
            f_ko.write(r["ko"] + "\n")
            f_meta.write(
                json.dumps(
                    {
                        "id": f"s{j:03d}",
                        "flores_line": r["flores_line"],
                        "en": r["en"],
                        "ko": r["ko"],
                        "len_en": len(r["en"]),
                        "len_ko": len(r["ko"]),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"pool after filtering: {len(pool)} / {len(en_lines)}")
    print(f"sampled: {N_SAMPLE} (seed {SEED}) -> {out}/sentences_{{en,ko}}.txt")


if __name__ == "__main__":
    main()
