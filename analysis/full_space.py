"""
Final faces in the full 199-dimensional space: cosine distance from the group prototype,
between-emotion geometry and path length, by group and BDI-II score.
"""

import os
import sys
import math
import csv
import random

import numpy as np
from scipy import stats as sp_stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.data_loader import discover_subject_folders            # noqa: E402
from common.bdi_parser import load_bdi          # noqa: E402
from common.constants import EMOTION_INDEX_MAP                     # noqa: E402

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
N_PERM = 5000
N_BOOT = 5000
SEED = 42
N_DIMS = 199
FINAL_GEN = 7
ROBUST_GENS = (5, 6, 7)
N_EMOTIONS = 13

# Emotion indices 1..13 in the fixed task order (EMOTION_INDEX_MAP), so the
# 13x13 matrices and 78-vectors are directly comparable across subjects.
EMO_IDX = list(range(1, N_EMOTIONS + 1))
EMO_NAME = {i: EMOTION_INDEX_MAP[i] for i in EMO_IDX}
FOCAL = {"Embarrassment", "Anger"}

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def cosine_distance(u, v):
    """Cosine distance = 1 - cosine similarity, range [0, 2].

    Returns NaN only if one vector has zero norm (never happens here because
    BFM prototypes are non-zero deviations from the mean face).
    """
    nu = np.linalg.norm(u)
    nv = np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return float("nan")
    cos = float(np.dot(u, v) / (nu * nv))
    cos = max(-1.0, min(1.0, cos))  # guard tiny FP overshoot
    return 1.0 - cos


def load_shape_array(folder, emo, gen):
    """Load a (199, n_faces) shape array for one emotion/generation.

    Files have a 1-line header (face-column indices). Column j = one face's
    199-D BFM shape coefficients. Returns array shaped (199, n_faces).
    """
    f = os.path.join(folder, "raw_arrays",
                     "shapeVals_emo%d_gen%d.csv" % (emo, gen))
    a = np.loadtxt(f, delimiter=",", skiprows=1)
    if a.ndim == 1:                       # single face -> column vector
        a = a.reshape(-1, 1)
    assert a.shape[0] == N_DIMS, "unexpected dim in %s: %s" % (f, a.shape)
    return a


def generation_centroid(folder, emo, gen):
    """Centroid (mean over faces) of a generation's population -> 199-vector."""
    return load_shape_array(folder, emo, gen).mean(axis=1)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def welch_t_stat(g1, g2):
    n1, n2 = len(g1), len(g2)
    m1, m2 = np.mean(g1), np.mean(g2)
    v1, v2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
    se = math.sqrt(v1 / n1 + v2 / n2)
    return (m1 - m2) / se if se > 0 else 0.0


def welch_full(g1, g2):
    """Welch t-test + pooled-SD Cohen's d with 95% CI. g1=Low Risk, g2=At Risk.

    Positive d => Low Risk > At Risk .
    """
    g1 = np.asarray(g1, float)
    g2 = np.asarray(g2, float)
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return None
    m1, m2 = g1.mean(), g2.mean()
    v1, v2 = g1.var(ddof=1), g2.var(ddof=1)
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se == 0:
        return None
    t = (m1 - m2) / se
    df_num = (v1 / n1 + v2 / n2) ** 2
    df_den = (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)
    df = df_num / df_den if df_den > 0 else n1 + n2 - 2
    p = 2 * sp_stats.t.sf(abs(t), df)
    pooled = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    d = (m1 - m2) / pooled if pooled > 0 else 0.0
    se_d = math.sqrt((n1 + n2) / (n1 * n2) + d ** 2 / (2 * (n1 + n2)))
    z = sp_stats.norm.ppf(0.975)
    return dict(t=t, df=df, p=p, mean_LR=m1, mean_AR=m2,
                sd_LR=math.sqrt(v1), sd_AR=math.sqrt(v2), n_LR=n1, n_AR=n2,
                d=d, ci_lo=d - z * se_d, ci_hi=d + z * se_d)


def _welch_t_masked(vals, mask):
    """Vectorized Welch t across many permutations.
    vals: (n,) ; mask: (P, n) boolean with group-1 (Low Risk) True.
    Returns (P,) t statistics."""
    n = vals.shape[0]
    n1 = mask.sum(1).astype(float)          # (P,)
    n2 = n - n1
    s1 = (vals * mask).sum(1)
    s2 = (vals * (~mask)).sum(1)
    m1 = s1 / n1
    m2 = s2 / n2
    # variances (ddof=1)
    v1 = ((mask * (vals - m1[:, None]) ** 2).sum(1)) / (n1 - 1)
    v2 = ((~mask * (vals - m2[:, None]) ** 2).sum(1)) / (n2 - 1)
    se = np.sqrt(v1 / n1 + v2 / n2)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, (m1 - m2) / se, 0.0)
    return t


def perm_p(vals, labels, n_perm=N_PERM, seed=SEED):
    """Two-sided label-shuffle permutation p on the Welch t statistic
    (vectorized). Group-1 = Low Risk; group sizes preserved under shuffle."""
    vals = np.asarray(vals, float)
    is_lr = np.asarray([g == "Low Risk" for g in labels])
    n, n1 = len(vals), int(is_lr.sum())
    obs = abs(_welch_t_masked(vals, is_lr[None, :])[0])
    rng = np.random.default_rng(seed)
    # Each row: pick n1 positions as Low Risk (preserves group sizes exactly).
    order = rng.random((n_perm, n)).argsort(1)
    mask = np.zeros((n_perm, n), bool)
    rows = np.arange(n_perm)[:, None]
    mask[rows, order[:, :n1]] = True
    null_t = np.abs(_welch_t_masked(vals, mask))
    return (int((null_t >= obs).sum()) + 1) / (n_perm + 1)


def bh_fdr(pvals):
    """Benjamini-Hochberg adjusted q-values."""
    n = len(pvals)
    idx = sorted(range(n), key=lambda i: pvals[i])
    q = [0.0] * n
    mq = 1.0
    for rank_i in range(n - 1, -1, -1):
        i = idx[rank_i]
        mq = min(mq, pvals[i] * n / (rank_i + 1))
        q[i] = min(mq, 1.0)
    return q


def _pearson_rows(X, Y):
    """Row-wise Pearson r for matched (P, n) matrices -> (P,)."""
    Xc = X - X.mean(1, keepdims=True)
    Yc = Y - Y.mean(1, keepdims=True)
    num = (Xc * Yc).sum(1)
    den = np.sqrt((Xc ** 2).sum(1) * (Yc ** 2).sum(1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def boot_ci_corr(x, y, kind="pearson", n_boot=N_BOOT, seed=SEED):
    """Bootstrap 95% CI for a correlation (resample participant pairs),
    vectorized. Spearman = Pearson on ranks."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    if kind == "spearman":
        x = sp_stats.rankdata(x)
        y = sp_stats.rankdata(y)
    est = _pearson_rows(x[None, :], y[None, :])[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (n_boot, n))
    boots = _pearson_rows(x[idx], y[idx])
    boots = boots[~np.isnan(boots)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return est, lo, hi


def permanova(vectors, labels, n_perm=N_PERM, seed=SEED):
    """One-way PERMANOVA (Anderson 2001) on Euclidean distances between the
    per-subject 78-vectors. Returns observed pseudo-F and permutation p."""
    X = np.asarray(vectors, float)
    labels = np.asarray(labels)
    N = len(labels)
    # Squared Euclidean distance matrix
    D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    total_ss = D2.sum() / (2 * N)

    def within_ss(lab):
        ss = 0.0
        for g in np.unique(lab):
            idx = np.where(lab == g)[0]
            ng = len(idx)
            if ng > 1:
                ss += D2[np.ix_(idx, idx)].sum() / (2 * ng)
        return ss

    a = len(np.unique(labels))
    ssw = within_ss(labels)
    ssa = total_ss - ssw
    F_obs = (ssa / (a - 1)) / (ssw / (N - a))
    rng = random.Random(seed)
    lab = list(labels)
    extreme = 0
    for _ in range(n_perm):
        rng.shuffle(lab)
        la = np.asarray(lab)
        ssw_p = within_ss(la)
        ssa_p = total_ss - ssw_p
        F_p = (ssa_p / (a - 1)) / (ssw_p / (N - a))
        if F_p >= F_obs:
            extreme += 1
    return F_obs, (extreme + 1) / (n_perm + 1)


# --------------------------------------------------------------------------- #
# Build prototypes
# --------------------------------------------------------------------------- #
def build_prototypes():
    """Return subjects dict:
        {sid: {'group','bdi','proto':{emo:vec},'proto_rob':{emo:vec},
               'traj':{emo:[6 step distances]}}}
    """
    bdi = load_bdi()
    folders = discover_subject_folders()
    subjects = {}
    for sid, folder in sorted(folders.items()):
        prof = bdi.get(sid)
        if prof is None:
            print("  skip %s: no BDI" % sid)
            continue
        proto, proto_rob, traj = {}, {}, {}
        for e in EMO_IDX:
            # Primary prototype: centroid of gen-7 selected faces
            proto[e] = generation_centroid(folder, e, FINAL_GEN)
            # Robustness: mean of gen 5,6,7 centroids
            proto_rob[e] = np.mean([generation_centroid(folder, e, g)
                                    for g in ROBUST_GENS], axis=0)
            # Trajectory: cosine distance between successive gen centroids
            cents = [generation_centroid(folder, e, g) for g in range(1, 8)]
            traj[e] = [cosine_distance(cents[g], cents[g + 1])
                       for g in range(6)]
        subjects[sid] = dict(group=prof["group"], bdi=prof["total_score"],
                             proto=proto, proto_rob=proto_rob, traj=traj)
    return subjects


# --------------------------------------------------------------------------- #
# Measures
# --------------------------------------------------------------------------- #
def within_affect(subjects, key="proto"):
    """Leave-one-out within-affect cosine distance.
    Returns {sid: {emo: distance}} using group prototype = mean of the OTHER
    subjects' prototypes for that emotion.
    """
    ids = list(subjects)
    out = {s: {} for s in ids}
    for e in EMO_IDX:
        P = np.array([subjects[s][key][e] for s in ids])      # (n_subj, 199)
        total = P.sum(axis=0)
        n = len(ids)
        for i, s in enumerate(ids):
            loo = (total - P[i]) / (n - 1)                    # LOO group proto
            out[s][e] = cosine_distance(P[i], loo)
    return out


def between_affect(subjects, key="proto"):
    """Per subject: mean off-diagonal cosine distance + upper-triangle 78-vec."""
    iu = np.triu_indices(N_EMOTIONS, k=1)
    mean_off, vec78 = {}, {}
    for s, d in subjects.items():
        P = np.array([d[key][e] for e in EMO_IDX])            # (13, 199)
        M = np.zeros((N_EMOTIONS, N_EMOTIONS))
        for a in range(N_EMOTIONS):
            for b in range(a + 1, N_EMOTIONS):
                M[a, b] = M[b, a] = cosine_distance(P[a], P[b])
        mean_off[s] = M[iu].mean()
        vec78[s] = M[iu]
    return mean_off, vec78


def trajectory_summ(subjects):
    """Per subject x emotion: total path length & mean step of gen-to-gen motion."""
    path_len = {s: {} for s in subjects}
    mean_step = {s: {} for s in subjects}
    for s, d in subjects.items():
        for e in EMO_IDX:
            steps = np.array(d["traj"][e], float)
            path_len[s][e] = np.nansum(steps)
            mean_step[s][e] = np.nanmean(steps)
    return path_len, mean_step


# --------------------------------------------------------------------------- #
# Group + continuous test runners for a per-emotion measure
# --------------------------------------------------------------------------- #
def run_per_emotion(measure, subjects, family_name):
    """measure: {sid: {emo: value}}. Runs Welch/d/perm per emotion + BH-FDR,
    and continuous BDI correlations per emotion + BH-FDR.
    Returns (group_rows, corr_rows)."""
    ids = list(subjects)
    groups = [subjects[s]["group"] for s in ids]
    bdi = [subjects[s]["bdi"] for s in ids]

    grp_rows, praw = [], []
    for e in EMO_IDX:
        vals = [measure[s][e] for s in ids]
        lr = [v for v, g in zip(vals, groups) if g == "Low Risk"]
        ar = [v for v, g in zip(vals, groups) if g == "At Risk"]
        w = welch_full(lr, ar)
        pp = perm_p(vals, groups)
        row = dict(family=family_name, emotion=EMO_NAME[e], **w, perm_p=pp)
        grp_rows.append(row)
        praw.append(w["p"])
    q_t = bh_fdr([r["p"] for r in grp_rows])
    q_perm = bh_fdr([r["perm_p"] for r in grp_rows])
    for r, a, b in zip(grp_rows, q_t, q_perm):
        r["fdr_p_welch"] = a
        r["fdr_p_perm"] = b

    corr_rows = []
    for e in EMO_IDX:
        vals = np.array([measure[s][e] for s in ids], float)
        rp, rp_lo, rp_hi = boot_ci_corr(bdi, vals, "pearson")
        rs, rs_lo, rs_hi = boot_ci_corr(bdi, vals, "spearman")
        p_pear = sp_stats.pearsonr(bdi, vals)[1]
        p_spear = sp_stats.spearmanr(bdi, vals)[1]
        corr_rows.append(dict(family=family_name, emotion=EMO_NAME[e],
                              pearson_r=rp, pear_lo=rp_lo, pear_hi=rp_hi,
                              pearson_p=p_pear, spearman_r=rs, spear_lo=rs_lo,
                              spear_hi=rs_hi, spearman_p=p_spear))
    for r, q in zip(corr_rows, bh_fdr([r["pearson_p"] for r in corr_rows])):
        r["fdr_pearson_p"] = q
    for r, q in zip(corr_rows, bh_fdr([r["spearman_p"] for r in corr_rows])):
        r["fdr_spearman_p"] = q
    return grp_rows, corr_rows


def run_scalar(measure, subjects, name):
    """measure: {sid: scalar}. One group test + one continuous correlation."""
    ids = list(subjects)
    groups = [subjects[s]["group"] for s in ids]
    bdi = [subjects[s]["bdi"] for s in ids]
    vals = [measure[s] for s in ids]
    lr = [v for v, g in zip(vals, groups) if g == "Low Risk"]
    ar = [v for v, g in zip(vals, groups) if g == "At Risk"]
    w = welch_full(lr, ar)
    pp = perm_p(vals, groups)
    rp, rp_lo, rp_hi = boot_ci_corr(bdi, np.array(vals, float), "pearson")
    rs, rs_lo, rs_hi = boot_ci_corr(bdi, np.array(vals, float), "spearman")
    grp = dict(measure=name, **w, perm_p=pp)
    corr = dict(measure=name, pearson_r=rp, pear_lo=rp_lo, pear_hi=rp_hi,
                pearson_p=sp_stats.pearsonr(bdi, vals)[1],
                spearman_r=rs, spear_lo=rs_lo, spear_hi=rs_hi,
                spearman_p=sp_stats.spearmanr(bdi, vals)[1])
    return grp, corr


# --------------------------------------------------------------------------- #
# CSV writers
# --------------------------------------------------------------------------- #
def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in r.items()})


GROUP_FIELDS = ["family", "emotion", "n_LR", "n_AR", "mean_LR", "mean_AR",
                "sd_LR", "sd_AR", "t", "df", "p", "d", "ci_lo", "ci_hi",
                "perm_p", "fdr_p_welch", "fdr_p_perm"]
CORR_FIELDS = ["family", "emotion", "pearson_r", "pear_lo", "pear_hi",
               "pearson_p", "fdr_pearson_p", "spearman_r", "spear_lo",
               "spear_hi", "spearman_p", "fdr_spearman_p"]


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def make_figure(subjects, within, between_mean, path):
    ids = list(subjects)
    groups = np.array([subjects[s]["group"] for s in ids])
    colors = {"Low Risk": "#4C72B0", "At Risk": "#C44E52"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # (a) Between-affect mean off-diagonal distance by group
    ax = axes[0]
    for gi, g in enumerate(["Low Risk", "At Risk"]):
        v = [between_mean[s] for s in ids if subjects[s]["group"] == g]
        x = np.random.default_rng(1).normal(gi, 0.06, len(v))
        ax.scatter(x, v, color=colors[g], alpha=0.7, s=30, label=g)
        ax.hlines(np.mean(v), gi - 0.2, gi + 0.2, color="k", lw=2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Low Risk", "At Risk"])
    ax.set_ylabel("Mean off-diagonal cosine distance")
    ax.set_title("(a) Between-affect separation")
    ax.legend(frameon=False, fontsize=8)

    # (b) Within-affect distance for the two focal emotions
    ax = axes[1]
    focal_e = [k for k, v in EMO_NAME.items() if v in FOCAL]
    positions, labels = [], []
    pos = 0
    for e in focal_e:
        for gi, g in enumerate(["Low Risk", "At Risk"]):
            v = [within[s][e] for s in ids if subjects[s]["group"] == g]
            x = np.random.default_rng(2).normal(pos, 0.06, len(v))
            ax.scatter(x, v, color=colors[g], alpha=0.7, s=28)
            ax.hlines(np.mean(v), pos - 0.2, pos + 0.2, color="k", lw=2)
            positions.append(pos); labels.append("%s\n%s" % (EMO_NAME[e], g))
            pos += 1
        pos += 0.6
    ax.set_xticks(positions); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Within-affect cosine distance (idiosyncrasy)")
    ax.set_title("(b) Focal emotions: idiosyncrasy")

    # (c) Within-affect (mean over emotions) vs continuous BDI
    ax = axes[2]
    mean_within = {s: np.mean([within[s][e] for e in EMO_IDX]) for s in ids}
    for g in ["Low Risk", "At Risk"]:
        xs = [subjects[s]["bdi"] for s in ids if subjects[s]["group"] == g]
        ys = [mean_within[s] for s in ids if subjects[s]["group"] == g]
        ax.scatter(xs, ys, color=colors[g], alpha=0.7, s=30, label=g)
    allx = np.array([subjects[s]["bdi"] for s in ids], float)
    ally = np.array([mean_within[s] for s in ids], float)
    b, a = np.polyfit(allx, ally, 1)
    xr = np.linspace(allx.min(), allx.max(), 50)
    ax.plot(xr, b * xr + a, "k--", lw=1)
    r = sp_stats.pearsonr(allx, ally)[0]
    ax.set_xlabel("BDI-II total"); ax.set_ylabel("Mean within-affect distance")
    ax.set_title("(c) Idiosyncrasy vs BDI-II (r=%.2f)" % r)
    ax.legend(frameon=False, fontsize=8)

    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    print("Building prototypes (gen-7 centroids) for all subjects ...")
    subjects = build_prototypes()
    ids = list(subjects)
    n_lr = sum(s["group"] == "Low Risk" for s in subjects.values())
    n_ar = sum(s["group"] == "At Risk" for s in subjects.values())
    print("  N=%d  (Low Risk=%d, At Risk=%d)" % (len(ids), n_lr, n_ar))

    # ---- Measure 2: within-affect ---------------------------------------- #
    within = within_affect(subjects, "proto")
    within_rob = within_affect(subjects, "proto_rob")
    grp_within, corr_within = run_per_emotion(within, subjects, "within_affect")
    write_csv(os.path.join(OUT_DIR, "within_affect_group.csv"),
              grp_within, GROUP_FIELDS)
    write_csv(os.path.join(OUT_DIR, "within_affect_bdi_corr.csv"),
              corr_within, CORR_FIELDS)

    # Robustness: correlation between gen-7 and gens5-7 within-affect distances
    rob_r = []
    for e in EMO_IDX:
        a = [within[s][e] for s in ids]
        b = [within_rob[s][e] for s in ids]
        rob_r.append(sp_stats.pearsonr(a, b)[0])
    print("  Within-affect gen7 vs gens5-7 robustness: mean r=%.3f (min %.3f)"
          % (np.mean(rob_r), np.min(rob_r)))

    # ---- Measure 3: between-affect --------------------------------------- #
    between_mean, vec78 = between_affect(subjects, "proto")
    grp_between, corr_between = run_scalar(between_mean, subjects,
                                           "between_affect_mean_offdiag")
    # Multivariate PERMANOVA on the 78-vectors
    labels = [subjects[s]["group"] for s in ids]
    F, p_perm = permanova([vec78[s] for s in ids], labels)
    grp_between["permanova_F"] = F
    grp_between["permanova_p"] = p_perm
    write_csv(os.path.join(OUT_DIR, "between_affect_group.csv"), [grp_between],
              ["measure", "n_LR", "n_AR", "mean_LR", "mean_AR", "sd_LR",
               "sd_AR", "t", "df", "p", "d", "ci_lo", "ci_hi", "perm_p",
               "permanova_F", "permanova_p"])
    write_csv(os.path.join(OUT_DIR, "between_affect_bdi_corr.csv"),
              [corr_between], ["measure", "pearson_r", "pear_lo", "pear_hi",
                               "pearson_p", "spearman_r", "spear_lo",
                               "spear_hi", "spearman_p"])

    # ---- Measure 4: trajectory geometry ---------------------------------- #
    path_len, mean_step = trajectory_summ(subjects)
    grp_traj, corr_traj = run_per_emotion(path_len, subjects, "trajectory_pathlen")
    write_csv(os.path.join(OUT_DIR, "trajectory_group.csv"),
              grp_traj, GROUP_FIELDS)
    write_csv(os.path.join(OUT_DIR, "trajectory_bdi_corr.csv"),
              corr_traj, CORR_FIELDS)

    # ---- Figure ---------------------------------------------------------- #
    make_figure(subjects, within, between_mean,
                os.path.join(OUT_DIR, "geometry_group_comparison.png"))

    # ---- Console summary of focal emotions ------------------------------- #
    def show(rows, label):
        print("\n%s" % label)
        for r in rows:
            if r["emotion"] in FOCAL:
                print("  %-14s d=%+.2f [%.2f,%.2f]  Welch p=%.3f  perm p=%.3f"
                      "  FDR(perm)=%.3f  (LR=%.4f, AR=%.4f)"
                      % (r["emotion"], r["d"], r["ci_lo"], r["ci_hi"], r["p"],
                         r["perm_p"], r["fdr_p_perm"], r["mean_LR"], r["mean_AR"]))
    show(grp_within, "WITHIN-AFFECT (idiosyncrasy) — focal emotions:")
    show(grp_traj, "TRAJECTORY (path length) — focal emotions:")
    print("\nBETWEEN-AFFECT mean off-diagonal:")
    gb = grp_between
    print("  d=%+.2f [%.2f,%.2f]  Welch p=%.3f  perm p=%.3f  |  "
          "PERMANOVA F=%.2f p=%.3f  (LR=%.4f, AR=%.4f)"
          % (gb["d"], gb["ci_lo"], gb["ci_hi"], gb["p"], gb["perm_p"],
             gb["permanova_F"], gb["permanova_p"], gb["mean_LR"], gb["mean_AR"]))

    # Smallest FDR q across the two per-emotion families (any signal at all?)
    min_q = min([r["fdr_p_perm"] for r in grp_within] +
                [r["fdr_p_perm"] for r in grp_traj])
    print("\nSmallest FDR(perm) q across within+trajectory families: %.3f" % min_q)
    print("\nOutputs written to: %s" % OUT_DIR)
    return subjects, grp_within, grp_traj, grp_between


if __name__ == "__main__":
    main()
