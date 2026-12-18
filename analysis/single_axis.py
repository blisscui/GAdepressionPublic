"""
Group comparisons on the mean shape coefficient (s-bar): convergence, net change, stability,
range and endpoint position. FDR correction, 5,000-iteration permutation tests and BDI-II correlations.
"""
import sys, os, math, csv, random
import numpy as np
from scipy import stats as sp_stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.data_loader import load_all_subjects
from common.constants import EMOTIONS

MAGNITUDE_METRICS = ['Endpoint position', 'Net change', 'Stability', 'Range']
CONVERGENCE_METRIC = ['Convergence']
ALL_METRICS = MAGNITUDE_METRICS + CONVERGENCE_METRIC
N_PERM = 5000
SEED = 42
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')

def welch_t_stat(g1, g2):
    """Return just the t-statistic for permutation testing speed."""
    n1, n2 = len(g1), len(g2)
    m1, m2 = np.mean(g1), np.mean(g2)
    v1, v2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
    se = math.sqrt(v1/n1 + v2/n2)
    return (m1 - m2) / se if se > 0 else 0

def welch_t_test_full(g1, g2):
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return None
    m1, m2 = np.mean(g1), np.mean(g2)
    v1, v2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
    se = math.sqrt(v1/n1 + v2/n2)
    if se == 0:
        return None
    t = (m1 - m2) / se
    df_num = (v1/n1 + v2/n2)**2
    df_den = (v1/n1)**2/(n1-1) + (v2/n2)**2/(n2-1)
    df = df_num/df_den if df_den > 0 else n1+n2-2
    p = 2 * sp_stats.t.sf(abs(t), df)
    pooled = math.sqrt(((n1-1)*v1 + (n2-1)*v2) / (n1+n2-2))
    d = (m1 - m2) / pooled if pooled > 0 else 0
    se_d = math.sqrt((n1+n2)/(n1*n2) + d**2/(2*(n1+n2)))
    z = sp_stats.norm.ppf(0.975)
    return {
        't': t, 'df': df, 'p': p,
        'mean_LR': m1, 'mean_AR': m2, 'sd_LR': math.sqrt(v1), 'sd_AR': math.sqrt(v2),
        'n_LR': n1, 'n_AR': n2, 'd': d, 'ci_lo': d-z*se_d, 'ci_hi': d+z*se_d,
    }

def bh_fdr(pvals):
    n = len(pvals)
    idx = sorted(range(n), key=lambda i: pvals[i])
    q = [0.0]*n
    mq = 1.0
    for rank_i in range(n-1, -1, -1):
        i = idx[rank_i]
        mq = min(mq, pvals[i]*n/(rank_i+1))
        q[i] = min(mq, 1.0)
    return q

def permutation_test(all_vals, group_labels, n_perm, seed):
    """Label-shuffle permutation test. Returns two-sided p-value."""
    rng = random.Random(seed)
    obs_t = welch_t_stat(
        [v for v, g in zip(all_vals, group_labels) if g == 'Low Risk'],
        [v for v, g in zip(all_vals, group_labels) if g == 'At Risk']
    )
    abs_obs = abs(obs_t)
    n_extreme = 0
    labels = list(group_labels)
    for _ in range(n_perm):
        rng.shuffle(labels)
        g1 = [v for v, g in zip(all_vals, labels) if g == 'Low Risk']
        g2 = [v for v, g in zip(all_vals, labels) if g == 'At Risk']
        if len(g1) < 2 or len(g2) < 2:
            continue
        null_t = welch_t_stat(g1, g2)
        if abs(null_t) >= abs_obs:
            n_extreme += 1
    return (n_extreme + 1) / (n_perm + 1)  # +1 for observed

def main():
    print("=" * 70)
    print("FINAL STATISTICAL ANALYSIS (N=57)")
    print("Separated FDR + 5,000-Iteration Permutation Testing")
    print("=" * 70)

    subjects_all = load_all_subjects(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'participants'),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'bdi_items.csv')
    )
    subjects = {k: v for k, v in subjects_all.items() if v.bdi_score is not None}
    
    print(f"\nN = {len(subjects)}")
    n_lr = sum(1 for s in subjects.values() if s.group == 'Low Risk')
    n_ar = sum(1 for s in subjects.values() if s.group == 'At Risk')
    print(f"Low Risk: {n_lr}, At Risk: {n_ar}")
    
    bdi_scores = [s.bdi_score for s in subjects.values()]
    print(f"BDI: M={np.mean(bdi_scores):.2f}, SD={np.std(bdi_scores, ddof=1):.2f}, "
          f"Mdn={np.median(bdi_scores):.0f}, Range={min(bdi_scores)}-{max(bdi_scores)}")

    # ── FAMILY 1: Magnitude metrics (52 tests) ──
    print("\n" + "=" * 70)
    print("FAMILY 1: Magnitude Metrics (4 metrics x 13 emotions = 52 tests)")
    print("=" * 70)
    
    mag_results = []
    for emo in EMOTIONS:
        for met in MAGNITUDE_METRICS:
            g1 = [s.get_metric(emo, met) for s in subjects.values() if s.group == 'Low Risk' and s.get_metric(emo, met) is not None]
            g2 = [s.get_metric(emo, met) for s in subjects.values() if s.group == 'At Risk' and s.get_metric(emo, met) is not None]
            res = welch_t_test_full(g1, g2)
            if res:
                mag_results.append({'emotion': emo, 'metric': met, **res})
    
    mag_ps = [r['p'] for r in mag_results]
    mag_qs = bh_fdr(mag_ps)
    for i, r in enumerate(mag_results):
        r['p_fdr'] = mag_qs[i]
        r['p_bonf'] = min(r['p'] * len(mag_results), 1.0)
    
    mag_results.sort(key=lambda r: r['p'])
    print(f"\n{'Emotion':<16} {'Metric':<12} {'d':>7} {'p':>10} {'p_FDR':>10} {'Sig':>5}")
    print("-" * 65)
    for r in mag_results[:15]:
        sig = "**F" if r['p_fdr'] < 0.05 else ("*" if r['p'] < 0.05 else "")
        print(f"{r['emotion']:<16} {r['metric']:<12} {r['d']:>7.3f} {r['p']:>10.6f} {r['p_fdr']:>10.6f} {sig:>5}")
    
    mag_fdr_sig = sum(1 for r in mag_results if r['p_fdr'] < 0.05)
    mag_unc_sig = sum(1 for r in mag_results if r['p'] < 0.05 and r['p_fdr'] >= 0.05)
    print(f"\nFDR-significant: {mag_fdr_sig}, Uncorrected-only: {mag_unc_sig}")

    # ── FAMILY 2: Convergence (13 tests) ──
    print("\n" + "=" * 70)
    print("FAMILY 2: Convergence (13 emotion-specific tests)")
    print("=" * 70)
    
    conv_results = []
    for emo in EMOTIONS:
        g1 = [s.get_metric(emo, 'Convergence') for s in subjects.values() if s.group == 'Low Risk' and s.get_metric(emo, 'Convergence') is not None]
        g2 = [s.get_metric(emo, 'Convergence') for s in subjects.values() if s.group == 'At Risk' and s.get_metric(emo, 'Convergence') is not None]
        res = welch_t_test_full(g1, g2)
        if res:
            conv_results.append({'emotion': emo, 'metric': 'Convergence', **res})
    
    conv_ps = [r['p'] for r in conv_results]
    conv_qs = bh_fdr(conv_ps)
    for i, r in enumerate(conv_results):
        r['p_fdr'] = conv_qs[i]
        r['p_bonf'] = min(r['p'] * len(conv_results), 1.0)
    
    conv_results.sort(key=lambda r: r['p'])
    print(f"\n{'Emotion':<16} {'d':>7} {'p':>10} {'p_FDR':>10} {'p_Bonf':>10} {'Sig':>5}")
    print("-" * 65)
    for r in conv_results:
        sig = "***B" if r['p_bonf'] < 0.05 else ("**F" if r['p_fdr'] < 0.05 else ("*" if r['p'] < 0.05 else ""))
        print(f"{r['emotion']:<16} {r['d']:>7.3f} {r['p']:>10.6f} {r['p_fdr']:>10.6f} {r['p_bonf']:>10.6f} {sig:>5}")
    
    conv_fdr_sig = sum(1 for r in conv_results if r['p_fdr'] < 0.05)
    print(f"\nFDR-significant: {conv_fdr_sig}")

    # ── PERMUTATION TESTING ──
    # Run on all findings with uncorrected p < .10
    print("\n" + "=" * 70)
    print(f"PERMUTATION TESTING ({N_PERM} iterations, label-shuffle)")
    print("=" * 70)
    
    all_results = mag_results + conv_results
    candidates = [r for r in all_results if r['p'] < 0.10]
    candidates.sort(key=lambda r: r['p'])
    
    print(f"\nTesting {len(candidates)} candidates (uncorrected p < .10):")
    for r in candidates:
        emo, met = r['emotion'], r['metric']
        vals, labels = [], []
        for s in subjects.values():
            v = s.get_metric(emo, met)
            if v is not None:
                vals.append(v)
                labels.append(s.group)
        
        p_perm = permutation_test(vals, labels, N_PERM, SEED)
        r['p_perm'] = p_perm
        
        status = "SURVIVES" if p_perm < 0.05 else "fails"
        print(f"  {emo:<16} {met:<13} d={r['d']:>7.3f}  p_param={r['p']:.6f}  p_perm={p_perm:.4f}  --> {status}")

    # ── CONTINUOUS CORRELATIONS ──
    print("\n" + "=" * 70)
    print("CONTINUOUS BDI CORRELATIONS (Pearson r)")
    print("=" * 70)
    
    corr_results = []
    for emo in EMOTIONS:
        for met in ALL_METRICS:
            pairs = [(s.bdi_score, s.get_metric(emo, met)) for s in subjects.values()
                     if s.get_metric(emo, met) is not None]
            if len(pairs) < 3:
                continue
            x, y = zip(*pairs)
            r_val, p_val = sp_stats.pearsonr(x, y)
            corr_results.append({'emotion': emo, 'metric': met, 'r': r_val, 'p': p_val, 'n': len(pairs)})
    
    corr_qs = bh_fdr([r['p'] for r in corr_results])
    for i, r in enumerate(corr_results):
        r['p_fdr'] = corr_qs[i]
    corr_results.sort(key=lambda r: r['p'])
    
    print(f"\nTop 10:")
    for r in corr_results[:10]:
        sig = "*" if r['p'] < 0.05 else ""
        print(f"  {r['emotion']:<16} {r['metric']:<13} r={r['r']:>7.4f}  p={r['p']:.6f}  p_FDR={r['p_fdr']:.6f} {sig}")

    # ── SAVE ALL RESULTS ──
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    path = os.path.join(OUTPUT_DIR, 'single_axis_results.csv')
    with open(path, 'w', newline='') as f:
        fields = ['emotion', 'metric', 'family', 'd', 'ci_lo', 'ci_hi', 't', 'df',
                  'mean_LR', 'sd_LR', 'n_LR', 'mean_AR', 'sd_AR', 'n_AR',
                  'p', 'p_fdr', 'p_bonf', 'p_perm']
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sorted(all_results, key=lambda x: x['p']):
            fam = 'Convergence' if r['metric'] == 'Convergence' else 'Magnitude'
            w.writerow({k: (f"{r[k]:.6f}" if isinstance(r.get(k), float) else r.get(k, ''))
                       for k in fields} | {'family': fam})
    print(f"\nSaved: {path}")

    # ── FINAL SUMMARY ──
    print("\n" + "=" * 70)
    print("PUBLICATION-READY SUMMARY")
    print("=" * 70)
    
    print(f"\nSample: N = {len(subjects)} (Low Risk: {n_lr}, At Risk: {n_ar})")
    print(f"BDI-II: M = {np.mean(bdi_scores):.2f}, SD = {np.std(bdi_scores, ddof=1):.2f}")
    
    print(f"\nFamily 1 (Magnitude, 52 tests): {mag_fdr_sig} FDR-significant, {mag_unc_sig} uncorrected-only")
    print(f"Family 2 (Convergence, 13 tests): {conv_fdr_sig} FDR-significant")
    
    print(f"\nKey findings:")
    for r in sorted(all_results, key=lambda x: x['p'])[:5]:
        fdr_str = f"p_FDR={r['p_fdr']:.4f}"
        perm_str = f"p_perm={r.get('p_perm', 'N/A')}" if r.get('p_perm') else ""
        print(f"  {r['emotion']} {r['metric']}: d={r['d']:.3f} [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}], "
              f"t({r['df']:.1f})={r['t']:.3f}, p={r['p']:.6f}, {fdr_str} {perm_str}")

if __name__ == '__main__':
    main()
