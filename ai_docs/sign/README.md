# Sign language (axis 05): Ayhem's work

Owner: **Ayhem**. Written 20 Dec 2026 from the code, logs and result files in Ayhem's working folder. On the team PC that folder is `Desktop/e-access/work ayhem/`, outside this repo. Paths below are relative to it. The scripts themselves still point at `/home/ayhem/Documents/Ayhem/ai/LST/` on Ayhem's Linux machine, where they were run (CUDA GPU with 6 GB).

**Update, 21 Dec 2026.** The source code is now in [`services/sign`](../../services/sign), and the app recognises signs that each person records. The final report adds a seventh method, a diffusion cloner: 24.4 % top-1 against 21.6 % for the baseline, still below one real extra signer (28.7 %). The results below are from before it.

**The data and models are not in the repo.** The data and model files total ≈ 3.7 GB, and some of the data cannot be published (see §7).

## 1. Summary

| | |
|---|---|
| What works | **Tounes-Sign-AI**: webcam → MediaPipe keypoints → automatic start/end detection of one sign → bidirectional GRU → Arabic subtitle, word by word, optionally spoken by the VoxCPM Derja voice |
| Vocabulary | **209 Tunisian Sign Language (LST) signs**, from 244 SooSL videos (one signer, about 1 video per sign) |
| Measured | 100 % top-1 on "pseudo-validation", which is augmented copies of the **same** videos. **It proves nothing about new signers.** No other person has been recorded yet |
| Research question | With only one signer, can a generative model invent "other signers" well enough to train a recognizer that works on real new people? |
| Answer so far | **No.** On Slovo, a held-out language with many signers, every generated-variant method stayed at or below the one-signer baseline (≈ 15–22 % top-1). Adding **one real** extra signer gave ≈ 29 %, and **four real** extra signers ≈ 54 % |
| Consequence | The next step is recording real Tunisian signers, which is what the site's plan already said (60–100 signs, 8–12 Deaf signers) |

## 2. The datasets

| Name | What | Where | Used for |
|---|---|---|---|
| **SooSL LST** | Tunisian Sign Language dictionary videos from `web.soosl.net` (project "Langue des signes tunisienne"). 244 mp4 files, labels taken from the Arabic word in the file name | `tounes_sign_ai/data/videos/` (58 MB); downloaded with `scrapper.py` (Selenium) | Training the TunSL recognizer (209 classes after merging the `(v._1)` variants) |
| **TunSL images** (Chakroun & Jerbi, SUP'COM + ATILS, 2022) | 4,423 still images, 224 × 224, of 57 signs by 7 people, in 5 categories (Demandes, Destinations, Famille, Jours, Transport). CC0-1.0 | `First-ever-Tunisian-Sign-Language-Dataset/` (git clone of `W7CH/First-ever-Tunisian-Sign-Language-Dataset`) | Downloaded; **not used by any script yet** (still images, not motion) |
| **ASL Citizen** | American SL, isolated signs, many signers | Skeletons: `skeletons/asl_citizen/` (16,686 clips) | Training the generators and critics |
| **INCLUDE** | Indian SL (Zenodo record 4010759) | `skeletons/include/` (322 clips); `download_zenodo.py` | Training the generators and critics |
| **Slovo** | Russian SL, many signers per sign | `skeletons/slovo/` (6,061 clips) | **Held out**: the honest test language, never seen by the generators |
| SooSL as skeletons | The same TunSL videos in the generator's format | `skeletons/tunsl_soosl/` (242 clips) | Generating TunSL variants |

`prepare_datasets.py` re-encodes the source zips into one layout (`datasets/<name>/videos/*.mp4`, 25 fps, ≤ 480 px, plus `metadata.csv`). `extract_skeletons.py` runs MediaPipe in parallel and writes one `.npz` per clip with:
- `kp`: shape (T, 59, 3), made of 17 pose points + 21 left-hand points + 21 right-hand points;
- `present`: shape (T, 3), saying whether the pose and each hand were detected in that frame;
- `fps`.

`clip_quality.py` repairs tracking glitches (collapsed shoulders, jumping joints, hands attached to the wrong wrist). It writes `normalized_v2_clean.npz`, and you use the cleaned data by setting `LST_CLEAN=1`.

## 3. The recognizer: `tounes_sign_ai/`

The README there is in French and complete. In short:

```
webcam ─► MediaPipe (pose 9 pts, hands 21+21, face ≈ 96 pts: lips, eyes, brows)
       ─► features: position, hand shape (wrist-relative), face in its own frame, hand presence, velocity
          in shoulder-width units, centred between the shoulders; gaps ≤ 6 frames interpolated   (tsl/features.py)
       ─► sign segmentation: start when a hand rises or moves, end after 10 still frames          (tsl/segmenter.py)
       ─► resample to 32 frames ─► BiGRU 2×128 + attention + max pooling, dropout 0.4               (tsl/model.py)
       ─► accept if p ≥ 0.60 and gap to 2nd ≥ 0.15, no repeat within 1 s                          (realtime.py)
       ─► Arabic subtitle (+ optional speech: tsl/speech.py → tts_server.py → VoxCPM voxcpm-tn)
```

| Step | Command | Notes |
|---|---|---|
| Check labels | `python check_labels.py` | Labels come from file names: Arabic kept, diacritics and digits removed, `(v._1)` variants merged |
| Extract | `python extract.py --pixel-variants 2` | 732 sequences in 22 min → 726 kept in `cache/train.pkl`; 20 flagged in `reports/extract_issues_train.txt` |
| Train | `python train.py` | 209 classes, 726 sequences (3–6 per class), features of dimension 483, 664 k parameters, 60 epochs ≈ 2 min → `models/sign_gru.pt` |
| Evaluate | `python evaluate.py --dtw` | Top-1/top-5, threshold curve, confusions, plus a DTW nearest-neighbour baseline (`tsl/dtw.py`). **Needs `data/test/`, which is empty** |
| Record more signers | `python record_clips.py --split test --signer <name> --reps 2` | Space bar to start and stop; writes `data/<split>/<label>/<signer>_<n>.mp4` |
| Live demo | `python realtime.py` | Q quits, C clears, D shows the keypoints; `--font` sets the Arabic font, `--conf`/`--margin` set thresholds |
| Speech | `tts_server.py --build` (in the VoxCPM environment) | Pre-synthesises the 209 words into `tts_cache/` (214 `.wav` files), all in one cloned voice; `realtime.py` plays them |

Augmentation (`tsl/augment.py`) makes 20 new variants of every clip each epoch. It varies speed, applies temporal crop, rotation and shear, arm reach, hand size and noise, and drops detection for 1–3 frames. `--pixel-variants` adds lighting, zoom and blur variants before MediaPipe runs.

Models in `tounes_sign_ai/models/`:

| File | What |
|---|---|
| `sign_gru.pt` | Classic augmentation |
| `sign_gru_cvae.pt`, `sign_gru_cvae15.pt` | Also trained on generated variants (`augment_tunsl.py` → `cache/train_cvae*.pkl`) |
| `*_last.pt` | Last-epoch checkpoints |

Known limits, stated in the README:
- **isolated signs only**, with a short pause between words;
- a sign outside the vocabulary is shown as its nearest neighbour when it passes the confidence threshold;
- one signer, so the real accuracy on other people is unknown.

## 4. The research line: generating "other signers"

The idea: train on many-signer languages (ASL Citizen, INCLUDE) a model of *how two people differ when doing the same sign*. Then apply it to the single TunSL signer to create new "people".

| Version | Files | What it changes |
|---|---|---|
| v1 skeleton cVAE | `sign_skeleton_cvae.ipynb`, `skeleton_cvae.pt` | Pairs (signer A, signer B, same sign); B aligned onto A by DTW; learns a displacement δ |
| v2 cVAE | `cvae_lib.py`, `train_cvae.py` → `skeleton_cvae_v2.pt`, `cvae_noslovo.pt`, `cvae_noasl.pt` | Better gap filling, DTW on GPU once per pair, masks for missing hands, lower β (z was unused in v1) |
| Rhythm cVAE | `cvae_rhythm.py`, `train_cvae_rhythm.py` → `cvae_rhythm_noslovo.pt` | Also learns the **time warp** (where a signer speeds up or holds), with z split into style and rhythm |
| Signer-style swap | `variant_gen.py`, `hand_frame.py`, `swap_bank*.npz` | Borrows a **real** person-to-person difference (offset, timing, hand dropouts) from another language and applies it to A. Hand-shape offsets are moved in a hand-local frame |
| Adversarial generator | `gen_adv.py` → `gen_adv_noslovo.pt`, `gen_adv2_noslovo.pt`; figure `gen_adv_architecture.png/pdf` | VAE + style swap, judged by a frozen **same-sign critic** (`sign_critic.py`, contrastive, 128-d) and a trained **realism critic**, plus a spread loss pushing variants to realistic distances |

The `_noslovo` and `_noasl` models never saw Slovo or ASL Citizen, so those languages can be used as honest tests.

## 5. Results

### 5.1 Does generated data replace real signers? (`small_slovo_test.py`, Slovo held out)

The setup: 150 Slovo signs. The classifier trains on **one clip of signer A per sign** and is tested on a **different real signer B**. The table gives the mean of 3 seeds (`small_slovo_test_v2_s{0,1,2}.json`).

| Training data | Top-1 | Top-5 |
|---|---:|---:|
| Signer A only (classic augmentation), **baseline** | **21.6 %** | 35.6 % |
| A + cVAE variants | 19.6 % | 38.0 % |
| cVAE variants only | 17.1 % | 35.3 % |
| A + rhythm cVAE variants | 20.7 % | 35.3 % |
| Rhythm cVAE variants only | 18.2 % | 34.2 % |
| A + style-swap variants | 15.6 % | 32.0 % |
| A + adversarial-generator variants | 20.0 % | 35.1 % |
| **A + 1 other real signer** | **29.3 %** | 51.3 % |
| **A + 4 other real signers** | **53.6 %** | 78.9 % |

The cleaned-data runs (`small_slovo_test_v2_clean_s*.json`, generator `adv2`) give the same picture: A only 16–27 %, A + adv2 19–26 %, A + 4 real 51–54 %.

The large run (`proxy_eval.py`) used 1,000 Slovo signs and 4,989 test clips, with 40 epochs:

| Setup | Top-1 | Top-5 |
|---|---:|---:|
| A, classic augmentation | 7.3–7.9 % | 17.3–18.7 % |
| A + cVAE | 7.8–8.3 % | 18.4–19.8 % |
| cVAE variants only | 7.4 % | 17.6 % |

All of these are within noise of each other. The same kind of test was also started on ASL Citizen (`proxy_asl_*.log`): 2,711 signs, 10,041 test clips, baseline 7.4 % top-1.

### 5.2 Why: generated variants are too close to the source (`variance_analysis.py`, `compare_visual.py`)

Distances are after DTW alignment, in shoulder widths, over 150 Slovo signs:

| Pair | Distance |
|---|---:|
| Real signer ↔ signer A | 0.43 |
| Real signer ↔ real signer | 0.42 |
| cVAE variant ↔ A | 0.18 |
| cVAE variant ↔ cVAE variant | 0.08 |
| Rhythm cVAE variant ↔ A | 0.17 |

So the cVAE variants sit about 2.5× closer to the source than a real person does, and about 5× closer to each other. The adversarial generator widens this (variant ↔ variant ≈ 0.24 on the arm) but still does not improve recognition. The charts are `compare_metrics*.png`, `compare_skeletons*_{1,2,3}.png`, `variance_real_vs_vae.png` and `tunsl_cvae_variants.png`.

### 5.3 On TunSL itself (`train_synthetic_tunsl.py`, `compare_gru.py`)

A BiGRU trained **only** on cVAE variants of the SooSL clips recognises the real clips at 100 %. On pixel-level variants it gets 70.0 % top-1 without classic augmentation and 99.6 % with it (`synthetic_only_train_cvae15_aug{0,1}.json`).

This shows the generated clips still carry the sign. It is **optimistic**, because every variant was made from the very clip it is tested on. It says nothing about new people.

## 6. How this relates to the project plan

The site (axis 05) planned the following:
- record 60–100 administrative signs with 8–12 Deaf signers (ATILS, AVAST, LaTICE/WebSign);
- isolated-sign recognition from keypoints;
- an avatar built from recorded clips, always captioned;
- a target of ≥ 70 % top-1 on signers not seen in training.

Ayhem's work:
- **built** the isolated-sign recognizer from keypoints (209 signs, real-time, with subtitles and VoxCPM speech, which connects to his TTS work in [../tts/README.md](../tts/README.md));
- **tested** the shortcut of synthetic signers and showed with a proper held-out test that it does not replace real people (about +32 points from 4 real signers, about 0 from generators);
- has **not** measured anything on real Tunisian signers other than the SooSL one, and has no avatar or production side yet.

Next steps, in the order the results support:
1. Record other people on the SooSL vocabulary with `record_clips.py`: test first, then val, then training clips. This gives the first honest number against the ≥ 70 % target.
2. Narrow the vocabulary to administrative signs (the 209 SooSL words are general vocabulary), working with ATILS. The TunSL image set came from the same association.
3. Package `tounes_sign_ai` as `services/sign` with an HTTP interface. Its output, an Arabic word sequence plus confidence, maps onto the planned channel contract `{ text, raw_text, modality: "sign", confidence }`.
4. Keep the generators as a research result. Do not use them as training data until a held-out test shows a gain.

## 7. Before anything goes into the public repo

- **SooSL videos** were downloaded from web.soosl.net. The dictionaries are CC BY-NC-ND 4.0 and their [terms](https://www.soosl.net/help/en/index.html?Termsofuse.html) (checked 21 Dec 2026) do not allow publishing them elsewhere without permission: no video, keypoints or model trained on them goes in this repo.
- **ASL Citizen, Slovo and INCLUDE** each have their own licence and terms. Check them before publishing models trained on them.
- The TunSL image set is CC0-1.0.
- Recordings of new signers are **personal data**: consent first, and keep only keypoints (site decision D9, Organic Law 2004-63).
- Commit code, configs and result JSON only. Large files (`*.npz`, `*.pt`, `*.pkl`, videos, `tts_cache/`) stay out of git or go to Hugging Face under a licence that allows it.
