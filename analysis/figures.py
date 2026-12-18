"""
Figures 2 and 3. Run after the other scripts, whose outputs it reads.
"""
import os, sys, csv, math, numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
REPO, OUT = os.path.dirname(HERE), os.path.join(HERE, "outputs")
sys.path.insert(0, HERE)
from common.data_loader import discover_subject_folders, load_all_subjects
from common.statistical_utils import calculate_metric

EMO = ["Embarrassment","Awe","Sadness","Fear","Happiness","Disgust","Amusement","Anger","Contempt","Surprise","Interest","Pride","Shame"]
ORDER = ["Embarrassment","Shame","Pride","Contempt","Anger","Sadness","Fear","Disgust","Happiness","Amusement","Surprise","Awe","Interest"]
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

F = discover_subject_folders(); B = load_all_subjects()
ids = [s for s in sorted(F) if s in B and B[s].bdi_score is not None]
lr = np.array([B[s].group == "Low Risk" for s in ids])

def load(folder, e, g):
    return np.loadtxt(os.path.join(folder, "raw_arrays", f"shapeVals_emo{e}_gen{g}.csv"), delimiter=",", skiprows=1).reshape(199, -1)

def welch_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = math.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) / (len(a)+len(b)-2))
    return (a.mean()-b.mean())/sp, stats.ttest_ind(a, b, equal_var=False).pvalue

def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o]*n/np.arange(1, n+1))[::-1])[::-1]; return np.minimum(q, 1)

# ---------------- per-subject curves for focal emotions ----------------
sbar = {e: np.array([B[s].get_generation_values(e) for s in ids]) for e in ["Embarrassment", "Anger"]}
cosc = {}
for e in ["Embarrassment", "Anger"]:
    ei = EMO.index(e) + 1; rows = []
    for s in ids:
        c = [load(F[s], ei, g).mean(1) for g in range(1, 8)]
        rows.append([np.dot(x, c[-1])/(np.linalg.norm(x)*np.linalg.norm(c[-1])) for x in c])
    cosc[e] = np.array(rows)

# ---------------- Figure 2: trajectories ----------------
fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.6), dpi=300, sharex=True)
gens = np.arange(1, 8)
for c, e in enumerate(["Embarrassment", "Anger"]):
    for r, (data, ylab) in enumerate([(sbar[e], "Mean shape coefficient (s̄)"), (cosc[e], "Cosine similarity to final face")]):
        a = ax[r, c]
        for mask, col, lab in [(lr, BLUE, "Low Risk (n = 40)"), (~lr, ORANGE, "At Risk (n = 17)")]:
            m = data[mask].mean(0); se = data[mask].std(0, ddof=1)/np.sqrt(mask.sum())
            a.fill_between(gens, m-se, m+se, color=col, alpha=0.18, linewidth=0)
            a.plot(gens, m, color=col, linewidth=2, marker="o", markersize=4, label=lab)
        if r == 0: a.axhline(0, color="#cccccc", linewidth=0.8, zorder=0)
        a.set_title(("Embarrassment" if c == 0 else "Anger") if r == 0 else "", fontsize=10, color=INK)
        if c == 0: a.set_ylabel(ylab, fontsize=9)
        if r == 1: a.set_xlabel("Generation"); a.set_xticks(gens)
        a.grid(axis="y", color="#eeeeee", linewidth=0.6)
ax[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
for r, lab in enumerate(["A", "B"]):
    ax[r, 0].text(-0.28, 1.04, lab, transform=ax[r, 0].transAxes, fontsize=11, fontweight="bold", color=INK)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "Figure2_trajectories.png"), dpi=300, facecolor="white")
fig.savefig(os.path.join(OUT, "Figure2_trajectories.pdf"), facecolor="white")

# ---------------- s-bar metric effect sizes  ----------------
SB = ["Convergence", "Net change", "Stability", "Range", "Endpoint position"]
SB_LAB = ["Conver-\ngence", "Net\nchange", "Stab-\nility", "Range", "Endpoint\nposition"]
dS, pS = np.zeros((13, 5)), np.zeros((13, 5))
for i, e in enumerate(EMO):
    for j, m in enumerate(SB):
        v = np.array([calculate_metric(B[s].get_generation_values(e), m) for s in ids])
        dS[i, j], pS[i, j] = welch_d(v[lr], v[~lr])
qS = np.zeros_like(pS)
qS[:, 0] = bh(pS[:, 0]); qS[:, 1:] = bh(pS[:, 1:].ravel()).reshape(13, 4)   # two FDR families

# ---------------- full-space effect sizes  ----------------
J = OUT
FS = [("convergence_cosine_group.csv", "Conver-\ngence"), ("net_change_cosine_group.csv", "Net\nchange"),
      ("stability_cosine_group.csv", "Stab-\nility"), ("range_cosine_group.csv", "Range"),
      ("pathlen_cosine_group.csv", "Path\nlength"), ("within_affect_group.csv", "Final-\nface\ndistance")]
dF, pF, qF = np.zeros((13, 6)), np.zeros((13, 6)), np.zeros((13, 6))
for j, (f, _) in enumerate(FS):
    rows = {r["emotion"]: r for r in csv.DictReader(open(os.path.join(J, f)))}
    for i, e in enumerate(EMO):
        r = rows[e]; dF[i, j], pF[i, j] = float(r["d"]), float(r["p"])
        qF[i, j] = float(r.get("fdr_p_welch") or r.get("fdr_q") or r.get("q") or "nan")

# ---------------- Figure 3: heatmap ----------------
cmap = LinearSegmentedColormap.from_list("div", ["#c0392b", "#f4a89a", "#efefef", "#9dc8f7", "#1757ac"])
idx = [EMO.index(e) for e in ORDER]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 5.2), dpi=300, gridspec_kw={"width_ratios": [5, 6]})
for a, d, p, q, labs, title in [(axs[0], dS, pS, qS, SB_LAB, "A  Mean shape coefficient (one axis)"),
                                (axs[1], dF, pF, qF, [l for _, l in FS], "B  Full 199-dimensional face space")]:
    D = d[idx]; P = p[idx]; Q = q[idx]
    im = a.imshow(D, cmap=cmap, vmin=-1.2, vmax=1.2, aspect="auto")
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            star = "**" if Q[i, j] < .05 else ("*" if P[i, j] < .05 else "")
            col = "white" if abs(D[i, j]) > 0.8 else INK
            a.text(j, i, f"{D[i, j]:.2f}{star}", ha="center", va="center", fontsize=6.5, color=col,
                   fontweight="bold" if star else "normal")
    a.set_xticks(range(len(labs))); a.set_xticklabels(labs, fontsize=7.5)
    a.xaxis.tick_top(); a.tick_params(length=0)
    a.set_yticks(range(13)); a.set_yticklabels(ORDER if a is axs[0] else [], fontsize=8)
    a.set_title(title, fontsize=9, color=INK, loc="left", pad=36)
    for sp in a.spines.values(): sp.set_visible(False)
    a.set_xticks(np.arange(-.5, D.shape[1], 1), minor=True); a.set_yticks(np.arange(-.5, 13, 1), minor=True)
    a.grid(which="minor", color="white", linewidth=1.5); a.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=axs, orientation="horizontal", fraction=0.04, pad=0.03, aspect=40)
cb.set_label("Cohen's d  (positive = higher in Low Risk; negative = higher in At Risk)", fontsize=8)
cb.outline.set_visible(False)
fig.savefig(os.path.join(OUT, "Figure3_effect_sizes.png"), dpi=300, facecolor="white", bbox_inches="tight")
fig.savefig(os.path.join(OUT, "Figure3_effect_sizes.pdf"), facecolor="white", bbox_inches="tight")

# checks
ie = EMO.index("Embarrassment"); ia = EMO.index("Anger")
print("emb conv sbar d=%.2f p=%.4f q=%.3f | anger stab d=%.2f p=%.3f | anger int d=%.2f p=%.3f | emb vel d=%.2f p=%.3f" % (
    dS[ie, 0], pS[ie, 0], qS[ie, 0], dS[ia, 2], pS[ia, 2], dS[ia, 4], pS[ia, 4], dS[ie, 1], pS[ie, 1]))
print("sbar FDR-sig cells:", int((qS < .05).sum()), " full FDR-sig cells:", int((qF < .05).sum()))

# exploratory check of Figure 2B: mean cosine similarity to final face over generations 2-6, per emotion
print("mean similarity, gens 2-6 (Low Risk vs At Risk):")
for e in ["Embarrassment", "Anger"]:
    v = cosc[e][:, 1:6].mean(1); d, p = welch_d(v[lr], v[~lr]); print(f"  {e}: d = {d:.2f}, p = {p:.3f}")
