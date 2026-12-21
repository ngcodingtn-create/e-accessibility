"""Vérifie que les labels arabes sont bien lus dans les noms de fichiers (AVANT toute extraction).

    python check_labels.py
    python check_labels.py --dir chemin/vers/videos
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from tsl import config as C
from tsl.data_io import scan_soosl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(C.VIDEOS_DIR))
    ap.add_argument("--show", type=int, default=15, help="nombre d'exemples affichés")
    a = ap.parse_args()

    items, bad = scan_soosl(Path(a.dir))
    print(f"Dossier : {a.dir}")
    print(f"Vidéos avec label arabe lu : {len(items)}   |   sans label : {len(bad)}")
    if bad:
        print("\n[!] Fichiers dont aucun mot arabe n'a été trouvé :")
        for p in bad[:20]:
            print("   ", p.name)

    by_label = defaultdict(list)
    for it in items:
        by_label[it["label"]].append(it)
    print(f"Classes (labels distincts) : {len(by_label)}")
    cnt = Counter(len(v) for v in by_label.values())
    print("Vidéos par classe :", dict(sorted(cnt.items())))

    print(f"\nExemples (nom de fichier -> label) :")
    for it in items[: a.show]:
        print(f"  {Path(it['path']).name[:60]:60s} -> {it['label']!r}  id={it['sign_id']} variante={it['variant']}")

    # même identifiant SooSL avec des labels différents, ou même label avec des identifiants différents
    ids = defaultdict(set)
    for it in items:
        if it["sign_id"] is not None:
            ids[it["sign_id"]].add(it["label"])
    odd = {k: v for k, v in ids.items() if len(v) > 1}
    if odd:
        print("\n[!] Même identifiant, labels différents :", list(odd.items())[:5])
    multi = {k: v for k, v in by_label.items() if len(v) > 1}
    if multi:
        print(f"\nClasses avec plusieurs vidéos ({len(multi)}) — variantes regroupées (MERGE_VARIANTS={C.MERGE_VARIANTS}) :")
        for k, v in list(multi.items())[:8]:
            print(f"  {k!r}: {[Path(i['path']).name[:30] for i in v]}")


if __name__ == "__main__":
    main()
