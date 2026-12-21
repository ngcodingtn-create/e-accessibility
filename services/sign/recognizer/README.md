# Tounes-Sign-AI — reconnaissance de la LST (signes isolés) → sous-titres arabes en temps réel

Webcam → MediaPipe (mains, corps, **bouche / yeux / sourcils**) → détection début/fin d'un signe →
modèle (GRU bidirectionnel sur la **séquence complète**) → filtre de confiance → sous-titre mot après mot.

## 1. Installation

```bash
python -m venv venv && source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt
python smoke_test.py          # doit afficher "TOUT EST OK" (données synthétiques, sans tes vidéos)
```
Python **3.9 à 3.12** (mediapipe 0.10.14 est volontairement pinné : les versions récentes ont supprimé `mp.solutions`).

## 2. Où mettre le dataset  ← la seule chose à faire

```
data/videos/        ← COPIE ICI LES 279 VIDÉOS SooSL (.mp4 …), telles quelles
```
Le label est lu dans le **nom du fichier** : on garde les mots arabes, on enlève les voyelles (tashkeel),
et on ignore les chiffres et « (v._1) ». Exemple : `0135_سِيدِي_بُوشعِيد_1730…mp4` → classe `سيدي بوشعيد`.
Les variantes d'un même mot (`(v._1)`…) sont regroupées dans la même classe (`MERGE_VARIANTS` dans `tsl/config.py`).

**Vérifie d'abord la lecture des labels :**
```bash
python check_labels.py
```
Tu dois voir ~279 classes et des labels corrects. Sinon, c'est le seul endroit à adapter : `tsl/labels.py`.

## 3. Lancer

```bash
python extract.py --pixel-variants 2     # vidéos → keypoints (≈ quelques minutes) ; --pixel-variants = variantes lumière/zoom/flou
python train.py                          # GRU bidirectionnel  -> models/sign_gru.pt
python realtime.py                       # webcam -> sous-titres   (Q = quitter, C = effacer, D = points MediaPipe)
```
`extract.py` écrit `reports/extract_issues_train.txt` : vidéos où les mains sont mal détectées ou où aucun geste n'est trouvé
(à regarder en premier si les résultats sont mauvais).

## 4. Ce que fait le projet (et pourquoi)

| Étape | Fichier | Détail |
|---|---|---|
| Keypoints | `tsl/features.py` | 9 points du haut du corps + 21+21 mains + ~96 points du visage (lèvres, yeux, sourcils). Coordonnées en « largeurs d'épaules », origine = milieu des épaules → indépendant de la distance à la caméra. Trous de détection ≤ 6 images comblés. |
| Features | idem | position, **forme de la main** (relative au poignet), **visage dans son propre repère** (bouche/yeux), présence des mains, **vitesse**. |
| Découpage | `tsl/segmenter.py` | Vidéos d'entraînement : on garde du premier au dernier geste (mains levées ou en mouvement) ; temps réel : buffer de 10 images + détection début/fin → **le signe est pris en entier**, dès que la main se lève. Même règle dans les deux cas. |
| Augmentation | `tsl/augment.py` | À chaque époque, 20 nouvelles variantes de chaque vidéo : vitesse variable, recadrage temporel, rotation/cisaillement, amplitude des bras, taille des mains, bruit, perte de détection de 1-3 images. Rien n'est supprimé au milieu du geste. En plus (`--pixel-variants`) : variantes au niveau des pixels (lumière, zoom, flou) avant MediaPipe. |
| Modèle | `tsl/model.py` | BiGRU 2 couches (128), attention + max sur le temps, dropout 0.4, label smoothing. `--arch lstm` / `--arch transformer` pour comparer. |
| Filtre | `realtime.py` | proba ≥ 0.60, écart ≥ 0.15 avec le 2ᵉ candidat, anti-doublon 1 s. |
| Baseline | `tsl/dtw.py` | plus proche voisin DTW, sans entraînement (`evaluate.py --dtw`). |

## 5. IMPORTANT : mesurer honnêtement

SooSL = **1 signeuse, ~1 vidéo par signe**. L'augmentation rend le modèle robuste (vitesse, cadrage, bruit),
mais **ne crée pas de nouveaux signeurs**. Le score affiché à l'entraînement sans `data/val` est une
« pseudo-validation » sur les mêmes vidéos : **il sera proche de 100 % et ne prouve rien**.

Pour une vraie mesure, enregistre d'**autres personnes** faisant les mêmes signes :
```bash
python record_clips.py --split test --signer amine --reps 2     # ESPACE = start/stop ; fichiers -> data/test/<label>/amine_1.mp4
python record_clips.py --split val  --signer sara               # (optionnel) validation -> sélection du meilleur modèle
python record_clips.py --split recordings --signer yassine --reps 5   # clips d'ENTRAÎNEMENT supplémentaires
python extract.py --splits train val test
python train.py
python evaluate.py --dtw          # top-1 / top-5, courbe seuil->précision, confusions, comparaison DTW
```
Le meilleur gain possible vient de **plus de clips de signeurs différents** (5-10 répétitions par signe), pas du choix du modèle.

## 6. Réglages utiles (`tsl/config.py`)

* Le début/fin de signe est mal détecté ? `Y_RAISED` (hauteur « main levée ») et `V_MOVE` (seuil de mouvement). `extract.py` signale les vidéos « aucun geste détecté ».
* Signes coupés en deux en temps réel → augmente `--end-wait` (10 → 15). Signes trop longs fusionnés → diminue-le.
* Trop de faux mots affichés → `--conf 0.7 --margin 0.2`. Trop peu → baisse-les (voir la table seuil/précision de `evaluate.py`).
* Comparer avec/sans visage : `python train.py --no-face`.
* Police arabe introuvable : `python realtime.py --font C:\Windows\Fonts\arial.ttf`.

## 7. Limites connues

* Signes **isolés** : demande une courte pause entre deux mots. Enchaînement continu = autre problème (corpus de phrases annotées).
* Un signe hors vocabulaire est affiché comme le plus proche s'il dépasse le seuil de confiance.
* Les gauchers (mains inversées) ne sont pas simulés : pas d'augmentation miroir, car elle est fausse pour les signes asymétriques.
* Windows : les noms de fichiers arabes sont gérés (copie temporaire en ASCII avant lecture OpenCV).
* **Licence SooSL** (CC BY-NC-ND, copie interdite) : garde les vidéos et le cache en local ; demande l'accord écrit (websoosl@sil.org) avant de publier modèle ou données dérivées.

## 8. Arborescence

```
data/videos/        279 vidéos SooSL            data/test/<label>/*.mp4   clips d'autres signeurs (test)
data/recordings/    clips d'entraînement en +   data/val/<label>/*.mp4    validation
check_labels.py  extract.py  train.py  evaluate.py  realtime.py  record_clips.py  smoke_test.py
tsl/  config · labels · features · segmenter · augment · dataset · model · infer · dtw · textdraw
```
