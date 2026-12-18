"""
Equivalence tests (TOST) for the full-space measures, and between-participant dispersion by group.
"""

import os
import sys
import csv
import math
import numpy as np
from scipy import stats as sp_stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from full_space import (          # noqa: E402
    build_prototypes, within_affect, between_affect, cosine_distance,
    EMO_IDX, EMO_NAME, bh_fdr,
)
from trajectories import (            # noqa: E402
    build as build_process, m_convergence, m_net_change,
)

OUT_DIR = os.path.join(HERE, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
Z90 = sp_stats.norm.ppf(0.95)     # 1.645, for 90% CI (TOST)
N_PERM = 5000
SEED = 42


# --------------------------------------------------------------------------- #
# (1) TOST equivalence
# --------------------------------------------------------------------------- #
def d_and_se(g1, g2):
    """pooled-SD Cohen's d and its approximate SE (same convention as the
    welch_full in full_space.py). g1 = Low Risk, g2 = At Risk."""
    g1 = np.asarray(g1, float)
    g2 = np.asarray(g2, float)
    n1, n2 = len(g1), len(g2)
    v1, v2 = g1.var(ddof=1), g2.var(ddof=1)
    pooled = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    d = (g1.mean() - g2.mean()) / pooled if pooled > 0 else 0.0
    se = math.sqrt((n1 + n2) / (n1 * n2) + d ** 2 / (2 * (n1 + n2)))
    return d, se


def tost_row(name, g1, g2):
    d, se = d_and_se(g1, g2)
    ci90_lo, ci90_hi = d - Z90 * se, d + Z90 * se
    min_delta = max(abs(ci90_lo), abs(ci90_hi))     # smallest bound TOST rejects
    # formal TOST vs conventional bounds: equivalence if 90% CI within (-b, b)
    def verdict(b):
        return "EQUIV" if (ci90_lo > -b and ci90_hi < b) else "inconcl."
    return dict(measure=name, d=round(d, 3), se_d=round(se, 3),
                ci90_lo=round(ci90_lo, 3), ci90_hi=round(ci90_hi, 3),
                min_rejectable_delta=round(min_delta, 3),
                tost_d0p5=verdict(0.5), tost_d0p8=verdict(0.8))


# --------------------------------------------------------------------------- #
# (5A) multivariate dispersion (within-group mean pairwise cosine distance)
# --------------------------------------------------------------------------- #
def dispersion_test(P, groups, n_perm=N_PERM, seed=SEED):
    """P: (n, 199) prototypes for one emotion. groups: array of 'Low Risk'/'At
    Risk'. Statistic = mean within-AR pairwise cos-dist - mean within-LR.
    Returns (disp_LR, disp_AR, perm_p_twosided)."""
    n = len(groups)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = cosine_distance(P[i], P[j])
    is_ar = (groups == "At Risk")
    n_ar = int(is_ar.sum())

    def disp(mask):
        k = mask.sum()
        return (mask @ D @ mask) / (k * (k - 1)) if k > 1 else np.nan

    obs = disp(is_ar.astype(float)) - disp((~is_ar).astype(float))
    rng = np.random.default_rng(seed)
    order = rng.random((n_perm, n)).argsort(1)
    extreme = 0
    for p in range(n_perm):
        m = np.zeros(n)
        m[order[p, :n_ar]] = 1.0
        stat = disp(m) - disp(1 - m)
        if abs(stat) >= abs(obs):
            extreme += 1
    disp_lr = disp((~is_ar).astype(float))
    disp_ar = disp(is_ar.astype(float))
    return disp_lr, disp_ar, (extreme + 1) / (n_perm + 1)


def main():
    print("Loading prototypes + dynamics ...")
    subs_geo = build_prototypes()
    subs_pro = build_process()
    ids = list(subs_geo)
    groups = np.array([subs_geo[s]["group"] for s in ids])
    lr_mask = groups == "Low Risk"
    ar_mask = groups == "At Risk"

    # ---------------- (1) TOST ---------------- #
    within = within_affect(subs_geo, "proto")
    between_mean, _ = between_affect(subs_geo, "proto")
    conv = {s: {e: m_convergence(subs_pro[s]["cos"][e]) for e in EMO_IDX}
            for s in ids}
    vel = {s: {e: m_net_change(subs_pro[s]["cos"][e]) for e in EMO_IDX}
           for s in ids}

    def split(measure_emo):
        vals = np.array([measure_emo[s] for s in ids])
        return vals[lr_mask], vals[ar_mask]

    tost_rows = []
    for e_name, e in [("Embarrassment", EMO_NAME_INV("Embarrassment")),
                      ("Anger", EMO_NAME_INV("Anger"))]:
        tost_rows.append(tost_row("convergence_cos [%s]" % e_name,
                                  *split({s: conv[s][e] for s in ids})))
        tost_rows.append(tost_row("net_change_cos [%s]" % e_name,
                                  *split({s: vel[s][e] for s in ids})))
        tost_rows.append(tost_row("within_affect [%s]" % e_name,
                                  *split({s: within[s][e] for s in ids})))
    tost_rows.append(tost_row("between_affect_mean_offdiag",
                              between_mean_split(between_mean, ids, lr_mask, ar_mask)[0],
                              between_mean_split(between_mean, ids, lr_mask, ar_mask)[1]))
    write_csv(os.path.join(OUT_DIR, "tost_equivalence.csv"), tost_rows,
              ["measure", "d", "se_d", "ci90_lo", "ci90_hi",
               "min_rejectable_delta", "tost_d0p5", "tost_d0p8"])

    print("\n=== (1) TOST EQUIVALENCE ===")
    print("  measure                          d      90%CI            "
          "min-rejectable-|d|  vs0.5  vs0.8")
    for r in tost_rows:
        print("  %-32s %+.2f  [%+.2f,%+.2f]      %.2f            %-8s %s"
              % (r["measure"], r["d"], r["ci90_lo"], r["ci90_hi"],
                 r["min_rejectable_delta"], r["tost_d0p5"], r["tost_d0p8"]))

    # ---------------- (5A) multivariate dispersion ---------------- #
    disp_rows = []
    for e in EMO_IDX:
        P = np.array([subs_geo[s]["proto"][e] for s in ids])
        dlr, dar, p = dispersion_test(P, groups)
        disp_rows.append(dict(emotion=EMO_NAME[e], disp_LR=round(dlr, 4),
                              disp_AR=round(dar, 4),
                              ratio_AR_LR=round(dar / dlr, 3), perm_p=round(p, 4)))
    for r, q in zip(disp_rows, bh_fdr([r["perm_p"] for r in disp_rows])):
        r["fdr_p"] = round(q, 4)
    write_csv(os.path.join(OUT_DIR, "dispersion_geometry.csv"), disp_rows,
              ["emotion", "disp_LR", "disp_AR", "ratio_AR_LR", "perm_p", "fdr_p"])

    # ---------------- (5B) dynamics variance (Brown-Forsythe) ---------------- #
    var_rows = []
    for metric_name, measure in [("convergence_cos", conv), ("net_change_cos", vel)]:
        for e in EMO_IDX:
            lr = np.array([measure[s][e] for s in ids])[lr_mask]
            ar = np.array([measure[s][e] for s in ids])[ar_mask]
            W, p = sp_stats.levene(lr, ar, center="median")
            var_rows.append(dict(metric=metric_name, emotion=EMO_NAME[e],
                                var_LR=round(lr.var(ddof=1), 5),
                                var_AR=round(ar.var(ddof=1), 5),
                                var_ratio_AR_LR=round(ar.var(ddof=1) /
                                                      lr.var(ddof=1), 3),
                                bf_W=round(W, 3), bf_p=round(p, 4)))
    # FDR within each metric family (13 each)
    for mn in ("convergence_cos", "net_change_cos"):
        fam = [r for r in var_rows if r["metric"] == mn]
        for r, q in zip(fam, bh_fdr([r["bf_p"] for r in fam])):
            r["fdr_p"] = round(q, 4)
    write_csv(os.path.join(OUT_DIR, "dynamics_variance.csv"), var_rows,
              ["metric", "emotion", "var_LR", "var_AR", "var_ratio_AR_LR",
               "bf_W", "bf_p", "fdr_p"])

    print("\n=== (5A) MULTIVARIATE DISPERSION (within-group mean pairwise "
          "cosine distance) ===")
    print("  emotion        disp_LR  disp_AR  AR/LR   perm_p  FDR_q")
    for r in disp_rows:
        star = "  <<" if r["emotion"] in ("Embarrassment", "Anger") else ""
        print("  %-13s  %.4f   %.4f   %.2f    %.3f   %.3f%s"
              % (r["emotion"], r["disp_LR"], r["disp_AR"], r["ratio_AR_LR"],
                 r["perm_p"], r["fdr_p"], star))
    pooled = pooled_dispersion(subs_geo, ids, groups)
    print("  POOLED across emotions: LR=%.4f AR=%.4f ratio=%.2f perm_p=%.3f"
          % pooled)

    print("\n=== (5B) DYNAMICS VARIANCE (Brown-Forsythe) — any FDR-sig ===")
    any_sig = [r for r in var_rows if r["fdr_p"] < 0.05]
    for r in var_rows:
        if r["emotion"] in ("Embarrassment", "Anger") or r["fdr_p"] < 0.05:
            print("  %-16s %-13s var LR/AR=%.4f/%.4f  ratio=%.2f  BF p=%.3f "
                  " FDR q=%.3f" % (r["metric"], r["emotion"], r["var_LR"],
                                   r["var_AR"], r["var_ratio_AR_LR"], r["bf_p"],
                                   r["fdr_p"]))
    print("\nFDR-significant dispersion (geometry):",
          [r["emotion"] for r in disp_rows if r["fdr_p"] < 0.05] or "NONE")
    print("FDR-significant dynamics-variance:",
          [(r["metric"], r["emotion"]) for r in any_sig] or "NONE")
    print("\nOutputs ->", OUT_DIR)


def EMO_NAME_INV(name):
    for k, v in EMO_NAME.items():
        if v == name:
            return k
    raise KeyError(name)


def between_mean_split(between_mean, ids, lr_mask, ar_mask):
    vals = np.array([between_mean[s] for s in ids])
    return vals[lr_mask], vals[ar_mask]


def pooled_dispersion(subs_geo, ids, groups):
    """Mean over emotions of each participant's cos-dist to own-group LOO
    centroid, compared LR vs AR by permutation."""
    per = {s: [] for s in ids}
    for e in EMO_IDX:
        P = {s: subs_geo[s]["proto"][e] for s in ids}
        for grp in ("Low Risk", "At Risk"):
            members = [s for s in ids if subs_geo[s]["group"] == grp]
            M = np.array([P[s] for s in members])
            tot = M.sum(0)
            for i, s in enumerate(members):
                loo = (tot - M[i]) / (len(members) - 1)
                per[s].append(cosine_distance(P[s], loo))
    mean_disp = {s: float(np.mean(per[s])) for s in ids}
    vals = np.array([mean_disp[s] for s in ids])
    is_ar = np.array([subs_geo[s]["group"] == "At Risk" for s in ids])
    obs = vals[is_ar].mean() - vals[~is_ar].mean()
    rng = np.random.default_rng(SEED)
    n, n_ar = len(ids), int(is_ar.sum())
    order = rng.random((N_PERM, n)).argsort(1)
    extreme = 0
    for p in range(N_PERM):
        m = np.zeros(n, bool)
        m[order[p, :n_ar]] = True
        if abs(vals[m].mean() - vals[~m].mean()) >= abs(obs):
            extreme += 1
    return (vals[~is_ar].mean(), vals[is_ar].mean(),
            vals[is_ar].mean() / vals[~is_ar].mean(), (extreme + 1) / (N_PERM + 1))


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


if __name__ == "__main__":
    main()
