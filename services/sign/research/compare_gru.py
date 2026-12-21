"""Compare TunSL BiGRU checkpoints on the same clips.

    python compare_gru.py models/sign_gru.pt models/sign_gru_cvae.pt ... --caches train sim_test sim_test_other

'train' = the SooSL clips themselves (memorisation check only).
'sim_*' = cVAE-simulated other signers that no model was trained on (different seed / different cVAE).
They are NOT real people: a real score needs recordings of other signers (record_clips.py --split test).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "tounes_sign_ai"))
from tsl.data_io import load_cache  # noqa: E402
from tsl.infer import load_model, predict_proba  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--caches", nargs="+", default=["train", "sim_test"])
    a = ap.parse_args()
    root = Path(__file__).resolve().parent / "tounes_sign_ai"
    caches = {c: load_cache(c) for c in a.caches}
    print(f"{'model':28s} " + " ".join(f"{c + ' top1/top5':>24s}" for c in a.caches))
    for m in a.models:
        model, ck = load_model(str(root / m))
        l2i = {l: i for i, l in enumerate(ck["labels"])}
        row = []
        for c, items in caches.items():
            its = [it for it in items if it["label"] in l2i and (c != "train" or it.get("tag", 0) == 0)]
            y = np.array([l2i[it["label"]] for it in its])
            order = np.argsort(-predict_proba(model, ck, [it["seq"] for it in its]), 1)
            row.append(f"{(order[:, 0] == y).mean():10.1%} / {(order[:, :5] == y[:, None]).any(1).mean():6.1%}"
                       f" (n={len(y)})")
        print(f"{m:28s} " + " ".join(f"{r:>24s}" for r in row))


if __name__ == "__main__":
    main()
