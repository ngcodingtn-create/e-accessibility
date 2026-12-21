"""Évaluation sur de VRAIS clips d'autres signeurs (data/test) + comparaison avec la baseline DTW.

    python extract.py --splits test
    python evaluate.py                    # modèle models/sign_gru.pt
    python evaluate.py --dtw              # + baseline DTW
    python evaluate.py --split val --model models/sign_lstm.pt
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from tsl import config as C
from tsl.data_io import load_cache
from tsl.infer import load_model, predict_proba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(C.MODELS_DIR / "sign_gru.pt"))
    ap.add_argument("--split", default="test", choices=["val", "test", "train"])
    ap.add_argument("--dtw", action="store_true")
    a = ap.parse_args()

    model, ck = load_model(a.model)
    labels = ck["labels"]
    l2i = {l: i for i, l in enumerate(labels)}
    items = load_cache(a.split)
    known = [it for it in items if it["label"] in l2i]
    unk = len(items) - len(known)
    if unk:
        print(f"[!] {unk} clips ignorés (label absent des classes d'entraînement)")
    if not known:
        raise SystemExit("Aucun clip évaluable.")
    y = np.array([l2i[it["label"]] for it in known])

    P = predict_proba(model, ck, [it["seq"] for it in known])
    order = np.argsort(-P, 1)
    top1 = (order[:, 0] == y).mean()
    top5 = np.mean([y[i] in order[i, :5] for i in range(len(y))])
    print(f"\n{a.split} : {len(known)} clips, {len(set(y))} classes")
    print(f"GRU/{ck['arch']}  top-1 = {top1:.1%}   top-5 = {top5:.1%}")
    if a.split == "train":
        print("(évaluer sur 'train' mesure la mémorisation, pas la généralisation)")

    # compromis seuil de confiance : couverture vs précision (sert à régler --conf en temps réel)
    conf = P.max(1)
    print("\nSeuil de confiance -> part de signes affichés / précision parmi les affichés")
    for th in (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9):
        m = conf >= th
        if m.any():
            print(f"  >= {th:.1f} : affichés {m.mean():6.1%}   précision {(order[m, 0] == y[m]).mean():6.1%}")

    errs = Counter((labels[y[i]], labels[order[i, 0]]) for i in range(len(y)) if order[i, 0] != y[i])
    if errs:
        print("\nConfusions les plus fréquentes (vrai -> prédit) :")
        for (t, p), n in errs.most_common(8):
            print(f"  {t}  ->  {p}   x{n}")

    rows = [(Path(it["path"]).name, it["label"], labels[order[i, 0]], f"{conf[i]:.3f}") for i, it in enumerate(known)]
    C.REPORTS_DIR.mkdir(exist_ok=True, parents=True)
    out = C.REPORTS_DIR / f"eval_{a.split}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["fichier", "vrai", "predit", "confiance"])
        w.writerows(rows)
    print(f"\nDétail : {out}")

    if a.dtw:
        from tsl.dtw import DTWClassifier
        ref = [dict(it, y=l2i[it["label"]]) for it in load_cache("train") if it["label"] in l2i and it.get("tag", 0) == 0]
        clf = DTWClassifier(ref, ck["T"])
        ok = ok5 = 0
        for i, it in enumerate(known):
            d = clf.scores(it["seq"], len(labels))
            o = np.argsort(d)
            ok += o[0] == y[i]
            ok5 += y[i] in o[:5]
        print(f"\nBaseline DTW (plus proche voisin)  top-1 = {ok / len(y):.1%}   top-5 = {ok5 / len(y):.1%}")


if __name__ == "__main__":
    main()
