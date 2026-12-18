"""
Principal component analysis of the final faces (components retained by parallel analysis),
group tests in component space, and task engagement.
"""
import os, sys, csv, json
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO, OUT = os.path.dirname(HERE), os.path.join(HERE, "outputs")
sys.path.insert(0, HERE)
from common.data_loader import discover_subject_folders, load_all_subjects  # noqa: E402

EMO = {1: "Embarrassment", 2: "Awe", 3: "Sadness", 4: "Fear", 5: "Happiness", 6: "Disgust", 7: "Amusement",
       8: "Anger", 9: "Contempt", 10: "Surprise", 11: "Interest", 12: "Pride", 13: "Shame"}
rng = np.random.default_rng(20261215)
os.makedirs(OUT, exist_ok=True)

def load(folder, e, g):
    a = np.loadtxt(os.path.join(folder, "raw_arrays", f"shapeVals_emo{e}_gen{g}.csv"), delimiter=",", skiprows=1)
    return a.reshape(199, -1)

def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)

F = discover_subject_folders(); B = load_all_subjects()
ids = [s for s in sorted(F) if s in B and B[s].bdi_score is not None]
group = np.array([B[s].group for s in ids]); bdi = np.array([B[s].bdi_score for s in ids], float)
X = np.zeros((len(ids), 13, 199))
for i, s in enumerate(ids):
    for e in EMO:
        X[i, e - 1] = load(F[s], e, 7).mean(axis=1)

# ---- 1-2. PCA + parallel analysis
D = X.reshape(-1, 199); Dc = D - D.mean(0)
ev = np.linalg.svd(Dc, compute_uv=False) ** 2 / (len(D) - 1)
null = np.zeros((1000, 199))
for k in range(1000):
    S = np.column_stack([rng.permutation(Dc[:, j]) for j in range(199)])
    null[k] = np.linalg.svd(S - S.mean(0), compute_uv=False) ** 2 / (len(D) - 1)
thr = np.percentile(null, 95, axis=0)
n_keep = int(np.argmax(ev <= thr)) if np.any(ev <= thr) else 199
d2 = np.diff(ev, 2); elbow = int(np.argmax(d2)) + 2  # largest change in slope, 1-based component count
varexp = ev / ev.sum()
with open(os.path.join(OUT, "pca_scree.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["component", "eigenvalue", "var_explained", "cum_var", "null95"])
    for k in range(30):
        w.writerow([k + 1, round(ev[k], 5), round(varexp[k], 5), round(varexp[:k + 1].sum(), 5), round(thr[k], 5)])

_, _, Vt = np.linalg.svd(Dc, full_matrices=False)
K = max(n_keep, 1)
Z = (Dc @ Vt[:K].T).reshape(len(ids), 13, K)

# ---- 3. emotion separability (labels shuffled within participant)
def between_ss(Zs):
    m = Zs.mean(axis=(0, 1)); return sum(len(Zs) * np.sum((Zs[:, e].mean(0) - m) ** 2) for e in range(13))
obs_ss = between_ss(Z); cnt = 0
for _ in range(5000):
    idx = np.argsort(rng.random((len(ids), 13)), axis=1)
    Zp = np.take_along_axis(Z, idx[:, :, None], axis=1); cnt += between_ss(Zp) >= obs_ss
p_emo = (cnt + 1) / 5001

# ---- 4. group + BDI tests per emotion
rows = []
lr = group == "Low Risk"
n = len(ids)
G = np.array([rng.permutation(lr) for _ in range(5000)])            # permuted group labels
def zsc(v): v = stats.rankdata(v) if v.ndim == 1 else np.apply_along_axis(stats.rankdata, 0, v); return (v - v.mean(0)) / v.std(0)
rb = zsc(bdi); PB = np.array([rng.permutation(rb) for _ in range(5000)])  # permuted ranked BDI
for e in range(13):
    Ze = Z[:, e]
    obs = np.linalg.norm(Ze[lr].mean(0) - Ze[~lr].mean(0))
    m1 = (G @ Ze) / G.sum(1, keepdims=True); m0 = ((~G) @ Ze) / (~G).sum(1, keepdims=True)
    null_d = np.linalg.norm(m1 - m0, axis=1)
    rz = zsc(Ze)
    rho_obs = np.max(np.abs(rb @ rz / n)); null_r = np.max(np.abs(PB @ rz / n), axis=1)
    rows.append(dict(emotion=EMO[e + 1], centroid_dist=obs, perm_p=(np.sum(null_d >= obs) + 1) / 5001,
                     max_abs_rho_bdi=rho_obs, bdi_perm_p=(np.sum(null_r >= rho_obs) + 1) / 5001))
for r, q in zip(rows, bh([r["perm_p"] for r in rows])): r["fdr_q"] = q
for r, q in zip(rows, bh([r["bdi_perm_p"] for r in rows])): r["bdi_fdr_q"] = q
with open(os.path.join(OUT, "pca_group_tests.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
    for r in rows: w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})

# ---- 5. engagement
eng = []
selgen = {g: [] for g in range(1, 7)}
for i, s in enumerate(ids):
    fo = F[s]; rec = [f for f in os.listdir(fo) if f.endswith("_trial_records.csv")][0]
    per = {g: [] for g in range(1, 7)}
    for r in csv.DictReader(open(os.path.join(fo, rec))):
        g = int(r["generation_col"])
        if g <= 6: per[g].append(sum(json.loads(r["stimChosen"])))
    allsel = sum(per.values(), [])
    meta = [f for f in os.listdir(fo) if f.endswith("_metadata.csv")][0]
    dur = float(next(csv.DictReader(open(os.path.join(fo, meta))))["expDuration"]) / 60
    eng.append(dict(subject=s, group=group[i], bdi=bdi[i], sel_per_gen=np.mean(allsel),
                    prop_zero=np.mean(np.array(allsel) == 0), duration_min=dur,
                    **{f"sel_gen{g}": np.mean(per[g]) for g in range(1, 7)}))
with open(os.path.join(OUT, "engagement_by_subject.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(eng[0])); w.writeheader()
    for r in eng: w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})

def welch(m):
    a = np.array([r[m] for r in eng if r["group"] == "Low Risk"]); b = np.array([r[m] for r in eng if r["group"] == "At Risk"])
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    rr = stats.pearsonr([r["bdi"] for r in eng], [r[m] for r in eng])
    return a.mean(), a.std(ddof=1), b.mean(), b.std(ddof=1), (a.mean() - b.mean()) / sp, stats.ttest_ind(a, b, equal_var=False).pvalue, rr[0], rr[1]

selrate = ", ".join("%.2f" % np.mean([r["sel_gen%d" % g] for r in eng]) for g in range(1, 7))
g1 = np.array([r["sel_gen1"] for r in eng]); g6 = np.array([r["sel_gen6"] for r in eng]); t16 = stats.ttest_rel(g6, g1)

with open(os.path.join(OUT, "RESULTS_pca_engagement.md"), "w") as f:
    f.write("# PCA on evolved prototypes and task engagement\n\n")
    f.write(f"N = {len(ids)} (Low Risk = {lr.sum()}, At Risk = {(~lr).sum()}); 741 prototypes x 199 dims.\n\n")
    f.write("## PCA\n\n")
    f.write(f"- PC1-PC5 variance explained: {', '.join(f'{v:.1%}' for v in varexp[:5])}; first 10 together {varexp[:10].sum():.1%}.\n")
    f.write(f"- Parallel analysis retains {n_keep} component(s) (eigenvalue above the 95th percentile of the shuffled null). Elbow at {elbow} component(s).\n")
    f.write(f"- Emotion separability in the retained space: permutation p = {p_emo:.4f}.\n")
    f.write(f"- Group (Low vs At Risk) centroid distance per emotion: smallest perm p = {min(r['perm_p'] for r in rows):.3f} "
            f"({min(rows, key=lambda r: r['perm_p'])['emotion']}), smallest FDR q = {min(r['fdr_q'] for r in rows):.3f}.\n")
    f.write(f"- Continuous BDI-II (max |rho| across retained PCs): smallest perm p = {min(r['bdi_perm_p'] for r in rows):.3f} "
            f"({min(rows, key=lambda r: r['bdi_perm_p'])['emotion']}), smallest FDR q = {min(r['bdi_fdr_q'] for r in rows):.3f}.\n\n")
    f.write("## Engagement\n\n| Measure | LR M (SD) | AR M (SD) | d | p | r with BDI (p) |\n|---|---|---|---|---|---|\n")
    for m, lab in [("sel_per_gen", "Faces selected per generation"), ("prop_zero", "Proportion zero-selection generations"), ("duration_min", "Task duration (min)")]:
        a, sa, b, sb, d, p, r, pr = welch(m)
        f.write(f"| {lab} | {a:.2f} ({sa:.2f}) | {b:.2f} ({sb:.2f}) | {d:.2f} | {p:.3f} | {r:.2f} ({pr:.3f}) |\n")
    f.write(f"\nSelection rate by generation (all): {selrate}; "
            f"gen 6 vs gen 1 paired t({len(eng) - 1}) = {t16.statistic:.2f}, p = {t16.pvalue:.2g}, d_z = {(g6 - g1).mean() / (g6 - g1).std(ddof=1):.2f}.\n")
print(open(os.path.join(OUT, "RESULTS_pca_engagement.md")).read())
