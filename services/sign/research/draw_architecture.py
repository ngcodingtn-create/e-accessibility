"""Paper-style figure of the adversarial style generator (gen_adv.py) -> gen_adv_architecture.{png,pdf}"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
INK, SUB = "#191919", "#555555"
GEN, GEN_E = "#e6f0fc", "#257de0"          # generator blocks
CRI, CRI_E = "#fdeee5", "#e0601f"          # critics
LOS, LOS_E = "#f3f3f3", "#8a8a8a"          # losses
INP, INP_E = "#ffffff", "#191919"          # data
TRN, TRN_E = "#eaf7f2", "#00a07e"          # training-only VAE path

fig, ax = plt.subplots(figsize=(17, 10.2))
ax.set_xlim(0, 1700); ax.set_ylim(1030, 0); ax.axis("off")


def box(x, y, w, h, title, lines=(), fc=GEN, ec=GEN_E, ls="-", tsize=10.5, lsize=8.3, lw=1.4, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8", fc=fc, ec=ec, lw=lw, ls=ls))
    n = len(lines)
    ty = y + h / 2 - (n * 16.5) / 2
    ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=tsize, color=INK,
            weight="bold" if bold else "normal")
    for i, l in enumerate(lines):
        ax.text(x + w / 2, ty + 18 + i * 16.5, l, ha="center", va="center", fontsize=lsize, color=SUB)
    return dict(l=(x, y + h / 2), r=(x + w, y + h / 2), t=(x + w / 2, y), b=(x + w / 2, y + h),
                c=(x + w / 2, y + h / 2), x=x, y=y, w=w, h=h)


def arrow(p, q, label=None, color=INK, ls="-", rad=0.0, lpos=0.5, loff=(0, -9), lw=1.3, ha="center"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if label:
        mx, my = p[0] + (q[0] - p[0]) * lpos + loff[0], p[1] + (q[1] - p[1]) * lpos + loff[1]
        ax.text(mx, my, label, ha=ha, va="center", fontsize=9.5, color=INK,
                bbox=dict(fc="white", ec="none", pad=1.2))


def poly(pts, label=None, color=INK, ls="-", lpos=None, lw=1.3):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, solid_capstyle="round")
    arrow(pts[-2], pts[-1], color=color, ls=ls, lw=lw)
    if label:
        x, y = lpos
        ax.text(x, y, label, ha="center", va="center", fontsize=10, color=INK, bbox=dict(fc="white", ec="none", pad=1.2))


def node(x, y, sym):
    ax.add_patch(Circle((x, y), 13, fc="white", ec=INK, lw=1.3))
    ax.text(x, y + 0.5, sym, ha="center", va="center", fontsize=13, color=INK)
    return (x, y)


# ---------------------------------------------------------------- frames
ax.add_patch(FancyBboxPatch((262, 60), 840, 555, boxstyle="round,pad=0,rounding_size=14", fc="none",
                            ec=GEN_E, lw=1.6, ls=(0, (6, 4))))
ax.text(262, 40, "Generator  $G$   (warm-started from the rhythm-aware cVAE)", fontsize=12, color=GEN_E,
        weight="bold", va="center")
ax.add_patch(FancyBboxPatch((262, 665), 1080, 175, boxstyle="round,pad=0,rounding_size=14", fc="none",
                            ec=TRN_E, lw=1.6, ls=(0, (6, 4))))
ax.text(280, 685, "Training only: VAE reconstruction path on real pairs (A, B), same weights as G",
        fontsize=11.5, color=TRN_E, weight="bold", va="center")

# ---------------------------------------------------------------- inputs
A = box(15, 125, 225, 82, "Source clip  $A$", ["64 frames × 59 joints × 3", "+ part mask $m_A$"], fc=INP, ec=INP_E)
DON = box(15, 285, 225, 130, "Donor pair  $(P,Q)$", ["2 real people, same sign,", "other language (bank of",
                                                    "2,000 ASL / INCLUDE pairs)",
                                                    "$o=\\mathrm{mean}_t(\\tilde Q-P)$"], fc=INP, ec=INP_E)
Z = box(15, 465, 225, 90, "$z\\sim\\mathcal{N}(0,\\tau^2 I)$", ["$z_{style}\\in\\mathbb{R}^{24}$",
                                                            "$z_{rhythm}\\in\\mathbb{R}^{8}$"], fc=INP, ec=INP_E)

# ---------------------------------------------------------------- generator internals
ES = box(285, 295, 195, 70, "Style encoder $E_s$", ["MLP 177 → 128 → 32"])
DEC = box(540, 115, 265, 100, "Decoder", ["2 × BiGRU (256)", "in: $[A,\\ m_A,\\ W(z_{style}\\oplus s)]$",
                                          "out: $\\delta\\in\\mathbb{R}^{64\\times177}$"])
GATE = box(540, 250, 265, 85, "Part gates", ["MLP$([s,\\ \\mathrm{mean}_t A])$ → sigmoid",
                                             "$\\gamma=(\\gamma_{arm},\\gamma_{pos},\\gamma_{shape})$"])
SPL = box(540, 365, 265, 70, "Split donor offset", ["arm · hand position · hand shape"])
RH = box(540, 475, 265, 90, "Rhythm head", ["BiGRU (128) → softplus → cumsum", "monotone time map $g$"])
MUL = node(880, 335, "⊗")
SUM = node(880, 165, "⊕")
WARP = box(945, 215, 140, 75, "Time warp", ["$v(t)=u(g(t))$"])
VIS = box(945, 385, 140, 95, "Visibility", ["$m_v=$ warp$(m_A)$", "∧ ¬ donor", "hand-drop"])

arrow((240, 160), (540, 155))
ax.text(385, 146, "$A,\\ m_A$", fontsize=10, color=INK, ha="center")
poly([(125, 125), (125, 95), (880, 95), (880, 152)])
ax.text(500, 86, "skip connection:  $A$", fontsize=9.5, color=INK, ha="center")
arrow((240, 330), ES["l"], label="$o$", loff=(0, -10))
arrow((240, 400), (540, 400), label="$o$", lpos=0.35, loff=(0, -10))
poly([(480, 330), (505, 330), (505, 195), (540, 195)])
arrow((505, 292), (540, 292))
ax.text(490, 318, "$s$", fontsize=11, color=INK)
poly([(240, 495), (520, 495), (520, 175), (540, 175)])
ax.text(470, 485, "$z_{style}$", fontsize=10, color=INK)
arrow((240, 530), (540, 530), label="$z_{rhythm}$", lpos=0.62, loff=(0, -11))
arrow(GATE["r"], (868, 329), label="$\\gamma$", lpos=0.55, loff=(0, -11))
arrow(SPL["r"], (868, 342))
arrow(DEC["r"], (867, 165), label="$\\delta$", loff=(0, -10))
arrow((880, 322), (880, 178), label="$\\gamma\\odot o$", lpos=0.5, loff=(-28, 0))
poly([(893, 165), (1015, 165), (1015, 215)])
ax.text(1000, 140, "$u=A+\\delta+\\gamma\\odot o$", fontsize=10.5, color=INK, ha="center",
        bbox=dict(fc="white", ec="none", pad=1))
poly([(805, 530), (925, 530), (925, 265), (945, 265)])
ax.text(935, 548, "$g$", fontsize=11, color=INK)
poly([(15, 360), (5, 360), (5, 595), (1015, 595), (1015, 480)])
ax.text(560, 587, "donor hand-out-of-view frames (applied with p = 0.5)", fontsize=9, color=SUB,
        bbox=dict(fc="white", ec="none", pad=1))
V = box(1125, 275, 140, 95, "Variant  $v$", ["$(v,\\ m_v)$", "K = 4 per A"], fc=INP, ec=INP_E)
arrow(WARP["r"], (1125, 305))
arrow(VIS["r"], (1125, 345))

# ---------------------------------------------------------------- critics + losses
B = box(1125, 110, 140, 100, "Real clips", ["$B^+$ same sign", "$N^-$ other signs"], fc=INP, ec=INP_E)
SC = box(1295, 75, 400, 135, "Same-sign critic $f$ (frozen)",
         ["MLP → 2×BiGRU(128) → attn + max pool → $\\mathbb{R}^{128}$",
          "pre-trained: SupCon on ASL Citizen + INCLUDE",
          "$\\mathcal{L}_{sign}=[\\cos(f(v),f(N^-))-\\cos(f(v),f(B^+,A))+m]_+$"], fc=CRI, ec=CRI_E)
D = box(1295, 245, 400, 125, "Realism critic $D$ (pair input)",
        ["$(A,\\cdot)$ → 4 × Conv1D + spectral norm", "→ patch logits over time",
         "real: $(A,B)$     fake: $(A,v)$",
         "$\\mathcal{L}_{adv}$: hinge loss"], fc=CRI, ec=CRI_E)
SP = box(1295, 400, 400, 195, "Spread regulariser (K variants of A)",
         ["", "$\\mathcal{L}_{spread}=\\sum_p\\log^2(d_{gen,p}\\,/\\,d_{real,p})$",
          "p ∈ {arm, hand position, hand shape}:",
          "distance to A and between variants ≈ real A → B",
          "$\\mathcal{L}_{div}=[\\cos(\\Delta_i,\\Delta_j)-0.45]_+$",
          "$\\mathcal{L}_{bone}=[\\mathrm{jitter}(u)-\\mathrm{jitter}(A)-\\epsilon]_+$"], fc=LOS, ec=LOS_E)
arrow(B["r"], (1295, 145))
arrow((1265, 195), (1295, 290))
arrow((1265, 290), (1295, 175))
arrow((1265, 320), (1295, 320))
arrow((1265, 355), (1295, 470))

# ---------------------------------------------------------------- training-only VAE path
DTW = box(290, 712, 230, 105, "DTW$(A,B)$", ["aligned target $\\tilde B$", "true time map $g^*$",
                                            "true offset $o_{AB}$"], fc=TRN, ec=TRN_E)
ENC = box(580, 712, 290, 105, "Posterior encoder", ["$q(z\\,|\\,A,\\tilde B,g^*)$", "2 × BiGRU (256) → $\\mu,\\ \\log\\sigma^2$",
                                                   "reparameterised $z$"], fc=TRN, ec=TRN_E)
REC = box(930, 705, 395, 120, "Reconstruction with $G$",
          ["$z$ from $q$,  donor offset $=o_{AB}$,  gates $\\gamma=1$",
           "$\\mathcal{L}_{rec}=\\|u-\\tilde B\\|^2$,    $\\mathcal{L}_{rhythm}=\\|g-g^*\\|^2$",
           "$\\beta\\,$KL with free bits 0.1"], fc=TRN, ec=TRN_E)
arrow(DTW["r"], ENC["l"])
arrow(ENC["r"], REC["l"])

# ---------------------------------------------------------------- objective + legend
ax.text(850, 895, "$\\mathcal{L}_G=\\mathcal{L}_{rec}+\\mathcal{L}_{rhythm}+\\beta\\mathrm{KL}"
        "+\\lambda_{sign}\\mathcal{L}_{sign}+\\lambda_{adv}\\mathcal{L}_{adv}+\\lambda_{spread}\\mathcal{L}_{spread}"
        "+\\lambda_{div}\\mathcal{L}_{div}+\\lambda_{bone}\\mathcal{L}_{bone}$"
        "          $\\mathcal{L}_D=\\mathbb{E}[1-D(A,B)]_++\\mathbb{E}[1+D(A,v)]_+$",
        ha="center", fontsize=13, color=INK)
ax.text(850, 932, "Inference on TunSL: one clip A per sign + random real donors from other languages + "
        "$z\\sim\\mathcal{N}(0,I)$ → K variants.  Critics and the VAE path are training-only.",
        ha="center", fontsize=10, color=SUB)
lx, ly = 20, 980
for fc, ec, lab in ((GEN, GEN_E, "generator"), (CRI, CRI_E, "critic"), (LOS, LOS_E, "loss / regulariser"),
                    (TRN, TRN_E, "training-only path"), (INP, INP_E, "data")):
    ax.add_patch(FancyBboxPatch((lx, ly - 8), 26, 16, boxstyle="round,pad=0,rounding_size=3", fc=fc, ec=ec, lw=1.2))
    ax.text(lx + 34, ly, lab, va="center", fontsize=10, color=INK)
    lx += {"generator": 170, "critic": 140, "loss / regulariser": 230, "training-only path": 235}.get(lab, 0)
ax.text(1690, ly, "$\\lambda_{sign}$=1,  $\\lambda_{adv}$=0.05,  $\\lambda_{spread}$=1,  $\\lambda_{div}$=0.5,  "
        "$\\lambda_{bone}$=2,  m = 0.1,  K = 4", ha="right", va="center", fontsize=9.5, color=SUB)

fig.savefig("gen_adv_architecture.png", dpi=150, bbox_inches="tight", facecolor="white")
fig.savefig("gen_adv_architecture.pdf", bbox_inches="tight", facecolor="white")
print("saved gen_adv_architecture.png / .pdf")
