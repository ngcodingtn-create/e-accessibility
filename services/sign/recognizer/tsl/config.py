"""Tous les réglages du projet au même endroit."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# ---- où mettre les données --------------------------------------------------
VIDEOS_DIR = DATA / "videos"          # <-- LES 279 VIDÉOS SooSL ICI (label arabe dans le nom du fichier)
RECORDINGS_DIR = DATA / "recordings"  # (optionnel) clips en plus pour l'entraînement : recordings/<label arabe>/*.mp4
VAL_DIR = DATA / "val"                # (optionnel) validation  : val/<label arabe>/*.mp4  (autres signeurs)
TEST_DIR = DATA / "test"              # (optionnel) test final  : test/<label arabe>/*.mp4 (autres signeurs)
CACHE_DIR = ROOT / "cache"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")

# ---- étiquettes -------------------------------------------------------------
# Les variantes "(v._1)" d'un même mot sont regroupées dans la même classe.
MERGE_VARIANTS = True

# ---- séquences --------------------------------------------------------------
T = 32            # nombre d'images après rééchantillonnage d'un signe
MAX_SIDE = 720    # les vidéos sont réduites à ce côté max avant MediaPipe (vitesse)

# ---- détection début / fin de signe (unités = largeur d'épaules) ------------
Y_RAISED = 0.9    # un poignet au-dessus de cette hauteur (sous le centre des épaules) = main levée
V_MOVE = 0.03     # déplacement du poignet par image au-dessus duquel la main "bouge"
PAD = 4           # images gardées avant/après le geste lors du découpage des vidéos
GAP_CLOSE = 8     # pause maximale à l'intérieur d'un signe (images)
MIN_RUN = 4       # un geste actif doit durer au moins ça
FILL_GAP = 6      # trous de détection (mains/visage) comblés par interpolation jusqu'à N images

# ---- temps réel -------------------------------------------------------------
PRE = 10            # images gardées AVANT le début détecté (pour ne pas perdre le début du signe)
START_CONFIRM = 2   # images actives consécutives pour déclarer le début
END_WAIT = 10       # images de repos consécutives pour déclarer la fin
MIN_LEN = 12        # segments plus courts = faux départ, ignorés
MAX_LEN = 150       # coupe forcée (≈ 5 s à 30 fps)

# ---- augmentation (sur les keypoints normalisés) ----------------------------
AUG = dict(
    crop=0.10,        # rogne jusqu'à 10 % au début / à la fin
    warp=0.35,        # variation de vitesse non uniforme (±35 %)
    rot=10.0,         # rotation (degrés)
    shear=0.08,
    reach=0.10,       # amplitude des bras / mains (±10 %)
    aniso=0.05,
    shift=0.05,       # décalage (en largeurs d'épaules)
    hand_scale=0.10,  # taille de la main autour du poignet
    noise=0.008,      # bruit gaussien sur chaque point
    dropout_p=0.25,   # proba de perdre une main quelques images
    dropout_len=3,
)
