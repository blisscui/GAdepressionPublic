"""
Split-half reliability, cross-participant consistency, emotion decoding,
robustness to the BDI-II cutoff, and task engagement.
"""

import os
import sys
import csv
import numpy as np
from scipy import stats as sp_stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from full_space import (          # noqa: E402
    build_prototypes, within_affect, between_affect, cosine_distance,
    load_shape_array, welch_full, perm_p, EMO_IDX, EMO_NAME,
)
from trajectories import (            # noqa: E402
    build as build_process, m_convergence, m_net_change,
)
from common.data_loader import discover_subject_folders   # noqa: E402

OUT_DIR = os.path.join(HERE, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
RNG = np.random.default_rng(42)


# --------------------------------------------------------------------------- #
# (1) reliability + positive control
# --------------------------------------------------------------------------- #
def reliability(folders, ids):
    """Split-half reliability of prototypes using pooled gen 5-7 faces."""
    within_split, protos = {e: [] for e in EMO_IDX}, {e: {} for e in EMO_IDX}
    for sid in ids:
        for e in EMO_IDX:
            faces = np.hstack([load_shape_array(folders[sid], e, g)
                               for g in (5, 6, 7)])          # (199, nfaces)
            k = faces.shape[1]
            idx = RNG.permutation(k)
            h1 = faces[:, idx[:k // 2]].mean(1)
            h2 = faces[:, idx[k // 2:]].mean(1)
            within_split[e].append(cosine_distance(h1, h2))
            protos[e][sid] = faces.mean(1)
    # between-person distance per emotion (mean pairwise)
    rows = []
    for e in EMO_IDX:
        P = np.array([protos[e][s] for s in ids])
        bp = [cosine_distance(P[i], P[j])
              for i in range(len(ids)) for j in range(i + 1, len(ids))]
        wi = float(np.mean(within_split[e]))
        be = float(np.mean(bp))
        rows.append(dict(emotion=EMO_NAME[e], within_split=round(wi, 4),
                         between_person=round(be, 4),
                         discriminability_ratio=round(be / wi, 2),
                         reliability=round(1 - wi / be, 3)))
    return rows


def positive_control(subs_geo, ids):
    """Cross-participant consistency of the 13x13 emotion geometry vs a
    dimension-shuffled null."""
    _, vec78 = between_affect(subs_geo, "proto")
    V = np.array([vec78[s] for s in ids])          # (n, 78)
    # observed: mean pairwise Pearson r among participants' 78-vectors
    C = np.corrcoef(V)
    iu = np.triu_indices(len(ids), 1)
    obs = float(np.mean(C[iu]))
    # null: shuffle the 199 dims independently per participant, recompute
    null = []
    protos = {s: np.array([subs_geo[s]["proto"][e] for e in EMO_IDX])
              for s in ids}
    for _ in range(80):
        Vn = []
        for s in ids:
            Pp = protos[s].copy()
            perm = RNG.permutation(Pp.shape[1])
            Pp = Pp[:, perm]
            M = np.zeros((13, 13))
            for a in range(13):
                for b in range(a + 1, 13):
                    M[a, b] = M[b, a] = cosine_distance(Pp[a], Pp[b])
            Vn.append(M[np.triu_indices(13, 1)])
        Cn = np.corrcoef(np.array(Vn))
        null.append(np.mean(Cn[iu]))
    null = np.array(null)
    p = (np.sum(null >= obs) + 1) / (len(null) + 1)
    return obs, float(null.mean()), p


# --------------------------------------------------------------------------- #
# (2) emotion decoding
# --------------------------------------------------------------------------- #
def decoding(subs_geo, ids):
    """Match each final face to the nearest of the 13 leave-one-out group prototypes (cosine)."""
    P = np.array([[subs_geo[s]["proto"][e] for e in EMO_IDX] for s in ids])
    total, n, correct = P.sum(0), len(ids), 0
    for i in range(n):
        loo = (total - P[i]) / (n - 1)
        for k in range(len(EMO_IDX)):
            d = [cosine_distance(P[i, k], loo[j]) for j in range(len(EMO_IDX))]
            correct += int(np.argmin(d) == k)
    N = n * len(EMO_IDX)
    p = sp_stats.binomtest(correct, N, 1 / len(EMO_IDX), alternative="greater").pvalue
    return correct, N, p


# --------------------------------------------------------------------------- #
# (3) threshold robustness
# --------------------------------------------------------------------------- #
def threshold_robustness(subs_geo, subs_pro, ids, bdi):
    within = within_affect(subs_geo, "proto")
    between_mean, _ = between_affect(subs_geo, "proto")
    conv = {s: m_convergence(subs_pro[s]["cos"][EMO_NAME_INV("Embarrassment")])
            for s in ids}
    measures = {
        "convergence_cos_Embarrassment": conv,
        "within_affect_Embarrassment":
            {s: within[s][EMO_NAME_INV("Embarrassment")] for s in ids},
        "between_affect_mean_offdiag": between_mean,
    }
    schemes = []
    b = np.array([bdi[s] for s in ids])
    # scheme A: >=20 vs <14
    hi = b >= 20
    lo = b < 14
    schemes.append(("BDI>=20 vs <14 (n=%d/%d)" % (hi.sum(), lo.sum()), hi, lo))
    # scheme B: top vs bottom tertile
    t1, t2 = np.percentile(b, [100 / 3, 200 / 3])
    schemes.append(("tertile top vs bottom (n=%d/%d)"
                    % ((b > t2).sum(), (b <= t1).sum()), b > t2, b <= t1))
    rows = []
    for mname, meas in measures.items():
        vals = np.array([meas[s] for s in ids], float)
        for label, hi_m, lo_m in schemes:
            g_hi, g_lo = vals[hi_m], vals[lo_m]     # hi = more depressed = AR
            w = welch_full(g_lo, g_hi)              # positive d = low > high
            rows.append(dict(measure=mname, scheme=label,
                             n_low=int(lo_m.sum()), n_high=int(hi_m.sum()),
                             d=round(w["d"], 3), ci_lo=round(w["ci_lo"], 3),
                             ci_hi=round(w["ci_hi"], 3), p=round(w["p"], 4)))
    return rows


# --------------------------------------------------------------------------- #
# (4) engagement / quality confound
# --------------------------------------------------------------------------- #
def engagement(folders, subs_geo, subs_pro, ids, bdi):
    n_sel, pathlen = {}, {}
    for s in ids:
        counts = [load_shape_array(folders[s], e, 7).shape[1] for e in EMO_IDX]
        n_sel[s] = float(np.mean(counts))
        pathlen[s] = float(np.mean([subs_pro[s]["pathlen"][e] for e in EMO_IDX]))
    groups = [subs_geo[s]["group"] for s in ids]
    b = [bdi[s] for s in ids]
    rows = []
    for name, meas in [("mean_faces_selected_gen7", n_sel),
                       ("mean_trajectory_pathlen", pathlen)]:
        vals = [meas[s] for s in ids]
        lr = [v for v, g in zip(vals, groups) if g == "Low Risk"]
        ar = [v for v, g in zip(vals, groups) if g == "At Risk"]
        w = welch_full(lr, ar)
        r, rp = sp_stats.pearsonr(b, vals)
        rows.append(dict(metric=name, mean_LR=round(np.mean(lr), 3),
                         mean_AR=round(np.mean(ar), 3), d=round(w["d"], 3),
                         group_p=round(w["p"], 4),
                         perm_p=round(perm_p(vals, groups), 4),
                         bdi_pearson_r=round(r, 3), bdi_p=round(rp, 4)))
    return rows


def EMO_NAME_INV(name):
    return [k for k, v in EMO_NAME.items() if v == name][0]


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    folders = discover_subject_folders()
    subs_geo = build_prototypes()
    subs_pro = build_process()
    ids = list(subs_geo)
    bdi = {s: subs_geo[s]["bdi"] for s in ids}

    # (1)
    rel = reliability(folders, ids)
    write_csv(os.path.join(OUT_DIR, "reliability.csv"), rel,
              ["emotion", "within_split", "between_person",
               "discriminability_ratio", "reliability"])
    obs_c, null_c, p_c = positive_control(subs_geo, ids)
    print("=== (1) RELIABILITY + POSITIVE CONTROL ===")
    print("  Prototype split-half: mean reliability=%.2f, discriminability "
          "ratio(between/within)=%.1f"
          % (np.mean([r["reliability"] for r in rel]),
             np.mean([r["discriminability_ratio"] for r in rel])))
    print("  Emotion-geometry cross-person consistency: r=%.3f vs shuffled "
          "null=%.3f, p=%.3f" % (obs_c, null_c, p_c))

    # (2)
    c, N, p_dec = decoding(subs_geo, ids)
    print("\n=== (2) EMOTION DECODING ===")
    print("  %d/%d correct = %.1f%% (chance %.1f%%), binomial p = %.3f"
          % (c, N, 100 * c / N, 100 / len(EMO_IDX), p_dec))

    # (3)
    thr = threshold_robustness(subs_geo, subs_pro, ids, bdi)
    write_csv(os.path.join(OUT_DIR, "cutoff_robustness.csv"), thr,
              ["measure", "scheme", "n_low", "n_high", "d", "ci_lo", "ci_hi", "p"])
    print("\n=== (3) BDI THRESHOLD ROBUSTNESS (headline measures) ===")
    for r in thr:
        print("  %-32s %-30s d=%+.2f [%+.2f,%+.2f] p=%.3f"
              % (r["measure"], r["scheme"], r["d"], r["ci_lo"], r["ci_hi"],
                 r["p"]))

    # (4)
    eng = engagement(folders, subs_geo, subs_pro, ids, bdi)
    write_csv(os.path.join(OUT_DIR, "engagement.csv"), eng,
              ["metric", "mean_LR", "mean_AR", "d", "group_p", "perm_p",
               "bdi_pearson_r", "bdi_p"])
    print("\n=== (4) ENGAGEMENT / QUALITY CONFOUND ===")
    for r in eng:
        print("  %-26s LR=%.2f AR=%.2f  d=%+.2f group_p=%.3f  BDI r=%+.2f p=%.3f"
              % (r["metric"], r["mean_LR"], r["mean_AR"], r["d"], r["group_p"],
                 r["bdi_pearson_r"], r["bdi_p"]))
    print("\nOutputs ->", OUT_DIR)


if __name__ == "__main__":
    main()
