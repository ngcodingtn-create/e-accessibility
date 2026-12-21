# Sign language: recognizer and research code

Ayhem's source code. To simply use sign language in the app, you need nothing here: see [QUICKSTART.md](../../QUICKSTART.md).

| Folder | What |
|---|---|
| [recognizer/](recognizer/) | Webcam → MediaPipe → one sign at a time → BiGRU → Arabic word, spoken by VoxCPM. Python 3.9 to 3.12, see its [README](recognizer/README.md) |
| [research/](research/) | The study of generated "other signers" (cVAE, rhythm, adversarial) and its tests |

The app runs a TypeScript port of the recognizer in the browser: [`services/web/lib/sign`](../web/lib/sign).
The results are explained in [ai_docs/sign/README.md](../../ai_docs/sign/README.md).

**Not included:** the SooSL videos, the data taken from them and the models trained on them. SooSL's licence is
CC BY-NC-ND 4.0 and its [terms](https://www.soosl.net/help/en/index.html?Termsofuse.html) do not allow publishing them
elsewhere without permission. The research scripts also need datasets that you download yourself, so they do not run as is.
