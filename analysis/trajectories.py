"""
Trajectory metrics in the full 199-dimensional space. Each generation's mean face is scored by its
cosine similarity to the participant's final face; the same metrics are also computed on s-bar.
"""

import os
import sys
import csv
import numpy as np
from scipy import stats as sp_stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# Reuse the verified helpers from the geometry script (same folder).
from full_space import (          # noqa: E402
    generation_centroid, cosine_distance, welch_full, perm_p, bh_fdr,
    boot_ci_corr, EMO_IDX, EMO_NAME, N_PERM, SEED,
)
# Reuse the project loader for the ORIGINAL scalar baseline + BDI/group.
from common.data_loader import (                # noqa: E402
    discover_subject_folders, load_all_subjects,
)
from common.statistical_utils import calculate_metric   # noqa: E402

FOCAL = {"Embarrassment", "Anger"}
OUT_DIR = os.path.join(HERE, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


# --------------------------------------------------------------------------- #
# Metric definitions on a per-generation scalar curve (shared shapes)
# --------------------------------------------------------------------------- #
def m_convergence(curve):
    """First generation (1-based) at which the curve reaches 90% of its maximum."""
    mx = max(curve)
    if mx == 0:
        return 1
    thr = 0.9 * mx
    for i, v in enumerate(curve):
        if v >= thr:
            return i + 1
    return len(curve) + 1  # threshold never reached


def m_net_change(curve):
    """Last minus first."""
    return curve[-1] - curve[0]


def m_stability(curve):
    tail = curve[-5:]
    if len(tail) < 2:
        return 0.0
    m = sum(tail) / len(tail)
    return float(np.sqrt(sum((v - m) ** 2 for v in tail) / len(tail)))


def m_range(curve):
    return max(curve) - min(curve)


# --------------------------------------------------------------------------- #
# Build per-subject curves
# --------------------------------------------------------------------------- #
def build():
    """Return subjects dict with cosine curves + scalar curves + group/BDI."""
    folders = discover_subject_folders()
    base = load_all_subjects()          # gives group, bdi, scalar generations
    subs = {}
    for sid, folder in sorted(folders.items()):
        b = base.get(sid)
        if b is None or b.bdi_score is None:
            continue
        cos_curve, scal_curve, pathlen, norm_curve = {}, {}, {}, {}
        for e in EMO_IDX:
            cents = [generation_centroid(folder, e, g) for g in range(1, 8)]
            final = cents[-1]
            # cosine similarity to final form per generation (a_7 = 1)
            a = []
            for c in cents:
                nu, nv = np.linalg.norm(c), np.linalg.norm(final)
                cs = float(np.dot(c, final) / (nu * nv)) if nu and nv else 0.0
                a.append(max(-1.0, min(1.0, cs)))
            cos_curve[e] = a
            pathlen[e] = float(np.sum([cosine_distance(cents[g], cents[g + 1])
                                       for g in range(6)]))
            # DIAGNOSTIC: orientation-free magnitude trajectory = L2 norm of the
            # deviation from the neutral mean face, per generation. Decomposes the
            # original signed scalar into magnitude (here) vs orientation (cosine).
            norm_curve[e] = [float(np.linalg.norm(c)) for c in cents]
            # ORIGINAL scalar curve = shapeVals_mean per generation (gens 1..7)
            scal_curve[e] = b.get_generation_values(EMO_NAME[e])
        subs[sid] = dict(group=b.group, bdi=b.bdi_score, cos=cos_curve,
                         scal=scal_curve, pathlen=pathlen, norm=norm_curve)
    return subs


# --------------------------------------------------------------------------- #
# Per-emotion group test + continuous BDI, for a {sid:{emo:val}} measure
# --------------------------------------------------------------------------- #
def analyze(measure, subs, name):
    ids = list(subs)
    groups = [subs[s]["group"] for s in ids]
    bdi = [subs[s]["bdi"] for s in ids]
    grp_rows = []
    for e in EMO_IDX:
        vals = [measure[s][e] for s in ids]
        lr = [v for v, g in zip(vals, groups) if g == "Low Risk"]
        ar = [v for v, g in zip(vals, groups) if g == "At Risk"]
        w = welch_full(lr, ar)
        grp_rows.append(dict(measure=name, emotion=EMO_NAME[e], **w,
                             perm_p=perm_p(vals, groups)))
    for r, q in zip(grp_rows, bh_fdr([r["p"] for r in grp_rows])):
        r["fdr_p_welch"] = q
    for r, q in zip(grp_rows, bh_fdr([r["perm_p"] for r in grp_rows])):
        r["fdr_p_perm"] = q

    corr_rows = []
    for e in EMO_IDX:
        vals = np.array([measure[s][e] for s in ids], float)
        rp, rp_lo, rp_hi = boot_ci_corr(bdi, vals, "pearson")
        rs, rs_lo, rs_hi = boot_ci_corr(bdi, vals, "spearman")
        corr_rows.append(dict(measure=name, emotion=EMO_NAME[e],
                              pearson_r=rp, pear_lo=rp_lo, pear_hi=rp_hi,
                              pearson_p=sp_stats.pearsonr(bdi, vals)[1],
                              spearman_r=rs, spear_lo=rs_lo, spear_hi=rs_hi,
                              spearman_p=sp_stats.spearmanr(bdi, vals)[1]))
    for r, q in zip(corr_rows, bh_fdr([r["pearson_p"] for r in corr_rows])):
        r["fdr_pearson_p"] = q
    for r, q in zip(corr_rows, bh_fdr([r["spearman_p"] for r in corr_rows])):
        r["fdr_spearman_p"] = q
    return grp_rows, corr_rows


GF = ["measure", "emotion", "n_LR", "n_AR", "mean_LR", "mean_AR", "sd_LR",
      "sd_AR", "t", "df", "p", "d", "ci_lo", "ci_hi", "perm_p",
      "fdr_p_welch", "fdr_p_perm"]
CF = ["measure", "emotion", "pearson_r", "pear_lo", "pear_hi", "pearson_p",
      "fdr_pearson_p", "spearman_r", "spear_lo", "spear_hi", "spearman_p",
      "fdr_spearman_p"]


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in r.items()})


def focal_line(rows, label):
    print("\n%s" % label)
    print("  %-13s %-8s %-20s %-8s %-8s %-8s %-14s"
          % ("emotion", "d", "95% CI", "welch_p", "perm_p", "FDR_q",
             "means LR/AR"))
    for r in rows:
        star = "  <<" if r["emotion"] in FOCAL else ""
        if r["emotion"] in FOCAL or r["fdr_p_perm"] < 0.05:
            print("  %-13s %+.2f    [%+.2f,%+.2f]      %.3f    %.3f    %.3f    "
                  "%.3f/%.3f%s"
                  % (r["emotion"], r["d"], r["ci_lo"], r["ci_hi"], r["p"],
                     r["perm_p"], r["fdr_p_perm"], r["mean_LR"], r["mean_AR"],
                     star))


def main():
    subs = build()
    ids = list(subs)
    print("N=%d (Low Risk=%d, At Risk=%d)"
          % (len(ids), sum(subs[s]["group"] == "Low Risk" for s in ids),
             sum(subs[s]["group"] == "At Risk" for s in ids)))

    # ---- A. ORIGINAL SCALAR BASELINE (reproduction check) ---------------- #
    scal_conv = {s: {e: calculate_metric(subs[s]["scal"][e], "Convergence")
                     for e in EMO_IDX} for s in ids}
    scal_vel = {s: {e: calculate_metric(subs[s]["scal"][e], "Net change")
                    for e in EMO_IDX} for s in ids}
    g_sc, c_sc = analyze(scal_conv, subs, "convergence_SCALAR_orig")
    g_sv, c_sv = analyze(scal_vel, subs, "net_change_SCALAR_orig")
    write_csv(os.path.join(OUT_DIR, "convergence_scalar_orig_group.csv"), g_sc, GF)
    write_csv(os.path.join(OUT_DIR, "net_change_scalar_orig_group.csv"), g_sv, GF)

    # ---- A2. MAGNITUDE (L2-norm) DIAGNOSTIC: orientation-free ------------- #
    norm_conv = {s: {e: m_convergence(subs[s]["norm"][e]) for e in EMO_IDX}
                 for s in ids}
    norm_vel = {s: {e: m_net_change(subs[s]["norm"][e]) for e in EMO_IDX}
                for s in ids}
    g_nc, _ = analyze(norm_conv, subs, "convergence_NORM_magnitude")
    g_nv, _ = analyze(norm_vel, subs, "net_change_NORM_magnitude")
    write_csv(os.path.join(OUT_DIR, "convergence_norm_group.csv"), g_nc, GF)
    write_csv(os.path.join(OUT_DIR, "net_change_norm_group.csv"), g_nv, GF)

    # ---- B. 199-D COSINE VERSIONS ---------------------------------------- #
    cos_conv = {s: {e: m_convergence(subs[s]["cos"][e]) for e in EMO_IDX}
                for s in ids}
    cos_vel = {s: {e: m_net_change(subs[s]["cos"][e]) for e in EMO_IDX}
               for s in ids}
    cos_stab = {s: {e: m_stability(subs[s]["cos"][e]) for e in EMO_IDX}
                for s in ids}
    cos_range = {s: {e: m_range(subs[s]["cos"][e]) for e in EMO_IDX}
                 for s in ids}
    cos_path = {s: {e: subs[s]["pathlen"][e] for e in EMO_IDX} for s in ids}

    g_cc, c_cc = analyze(cos_conv, subs, "convergence_199D_cosine")
    g_cv, c_cv = analyze(cos_vel, subs, "net_change_199D_cosine")
    g_cs, c_cs = analyze(cos_stab, subs, "stability_199D_cosine")
    g_cr, c_cr = analyze(cos_range, subs, "range_199D_cosine")
    g_cp, c_cp = analyze(cos_path, subs, "pathlen_199D_cosine")

    for rows, fn in [(g_cc, "convergence_cosine_group.csv"),
                     (g_cv, "net_change_cosine_group.csv"),
                     (g_cs, "stability_cosine_group.csv"),
                     (g_cr, "range_cosine_group.csv"),
                     (g_cp, "pathlen_cosine_group.csv")]:
        write_csv(os.path.join(OUT_DIR, fn), rows, GF)
    for rows, fn in [(c_cc, "convergence_cosine_bdi_corr.csv"),
                     (c_cv, "net_change_cosine_bdi_corr.csv"),
                     (c_cs, "stability_cosine_bdi_corr.csv"),
                     (c_cr, "range_cosine_bdi_corr.csv"),
                     (c_cp, "pathlen_cosine_bdi_corr.csv")]:
        write_csv(os.path.join(OUT_DIR, fn), rows, CF)

    # ---- Console report -------------------------------------------------- #
    print("\n" + "=" * 72)
    print("A. ORIGINAL SCALAR BASELINE (reproduction check)")
    focal_line(g_sc, "Convergence (scalar shapeVals_mean) -- focal emotions:")
    focal_line(g_sv, "Net change   (scalar shapeVals_mean) -- focal emotions:")
    print("\n  -- MAGNITUDE (L2-norm, orientation-free) diagnostic --")
    focal_line(g_nc, "Convergence (norm) -- focal + any FDR-sig emotion:")
    focal_line(g_nv, "Net change   (norm) -- focal + any FDR-sig emotion:")

    print("\n" + "=" * 72)
    print("B. 199-D COSINE CONVENTION")
    focal_line(g_cc, "Convergence_cos -- focal + any FDR-sig emotion:")
    focal_line(g_cv, "Net_change_cos    -- focal + any FDR-sig emotion:")
    focal_line(g_cs, "Stability_cos   -- focal + any FDR-sig emotion:")
    focal_line(g_cr, "Range_cos       -- focal + any FDR-sig emotion:")
    focal_line(g_cp, "PathLen_cos     -- focal + any FDR-sig emotion:")

    # ---- Bottom line ----------------------------------------------------- #
    all_cos_group = [("convergence", g_cc), ("net_change", g_cv),
                     ("stability", g_cs), ("range", g_cr), ("pathlen", g_cp)]
    all_cos_corr = [("convergence", c_cc), ("net_change", c_cv),
                    ("stability", c_cs), ("range", c_cr), ("pathlen", c_cp)]
    print("\n" + "=" * 72)
    print("BOTTOM LINE (199-D cosine convention):")
    sig_grp = [(nm, r["emotion"], r["d"], r["fdr_p_perm"])
               for nm, rows in all_cos_group for r in rows
               if r["fdr_p_perm"] < 0.05]
    sig_cor = [(nm, r["emotion"], r["pearson_r"], r["fdr_pearson_p"],
                r["spearman_r"], r["fdr_spearman_p"])
               for nm, rows in all_cos_corr for r in rows
               if min(r["fdr_pearson_p"], r["fdr_spearman_p"]) < 0.05]
    print("  FDR-significant GROUP differences:",
          sig_grp if sig_grp else "NONE")
    print("  FDR-significant continuous-BDI associations:",
          sig_cor if sig_cor else "NONE")
    # smallest q anywhere
    min_q = min(r["fdr_p_perm"] for _, rows in all_cos_group for r in rows)
    print("  smallest group FDR(perm) q across all cosine process metrics: %.3f"
          % min_q)
    print("\nOutputs ->", OUT_DIR)


if __name__ == "__main__":
    main()
