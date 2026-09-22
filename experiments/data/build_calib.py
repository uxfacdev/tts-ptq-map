"""Build the PTQ calibration sentence set from FLORES-200 *dev*."""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_sentences import clean, usable          # noqa: E402

SEED = 20260826          # distinct from the evaluation seed 20260815


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flores-dir", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--split", default="dev", choices=["dev", "devtest"])
    args = ap.parse_args()

    d = Path(args.flores_dir) / args.split
    suf = args.split
    en_lines = (d / f"eng_Latn.{suf}").read_text(encoding="utf-8").splitlines()
    ko_lines = (d / f"kor_Hang.{suf}").read_text(encoding="utf-8").splitlines()
    assert len(en_lines) == len(ko_lines), "FLORES files must be parallel"

    pool = []
    for i, (en, ko) in enumerate(zip(en_lines, ko_lines)):
        en, ko = clean(en), clean(ko)
        if usable(en, ko):
            pool.append({"flores_line": i, "en": en, "ko": ko})

    rng = random.Random(SEED)
    sample = rng.sample(pool, min(args.n, len(pool)))
    sample.sort(key=lambda r: r["flores_line"])

    out = Path(args.out)
    with open(out / "calib_en.txt", "w", encoding="utf-8") as f_en,\
         open(out / "calib_ko.txt", "w", encoding="utf-8") as f_ko,\
         open(out / "calib_meta.jsonl", "w", encoding="utf-8") as f_meta:
        for j, r in enumerate(sample):
            f_en.write(r["en"] + "\n")
            f_ko.write(r["ko"] + "\n")
            f_meta.write(json.dumps({
                "id": f"c{j:03d}", "split": args.split,
                "flores_line": r["flores_line"], "en": r["en"], "ko": r["ko"],
                "len_en": len(r["en"]), "len_ko": len(r["ko"]),
            }, ensure_ascii=False) + "\n")
    print(f"pool after filtering: {len(pool)} / {len(en_lines)} ({args.split})")
    print(f"calibration: {len(sample)} (seed {SEED}) -> {out}/calib_{{en,ko}}.txt")


if __name__ == "__main__":
    main()
