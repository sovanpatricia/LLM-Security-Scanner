"""Lab 6: statistical analysis of the results. Run after experiments/run_lab6.py.

Run from the repository root:  python experiments/lab6_stats.py
Outputs: reports/lab6/stats.json, reports/figures/lab6_bootstrap.png

Compares the step-4 model (svm_v2) with the Lab 6 chosen model on
  fresh_test  LlamaIndex, untouched until the single Lab 6 test run (6 pairs)
  app_test    Vanna + PandasAI, already used in steps 3 and 4 (15 pairs)
  pooled      both together (21 pairs), reported as a larger but not clean sample

Methods
  Paired bootstrap: 5000 resamples of vulnerable/repaired PAIRS (both files of a
     pair stay together, the same resample is used for both models), 95%
     percentile intervals for macro-F1, pair accuracy and detection F1, and for
     the difference chosen - step 4. p_boot = share of resamples where the
     difference is <= 0 (one-sided).
  Exact McNemar test (two-sided binomial test on discordant items) on
     file-level correctness and on pair-level exact correctness.
  Wilson 95% interval for pair accuracy (a proportion).
No parameter is chosen here; this script only describes the uncertainty.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments'))
from run_app_experiments import APP_CLASSES, app_metrics  # noqa: E402

RES = ROOT / 'reports/lab6/results.json'
OUT = ROOT / 'reports/lab6/stats.json'
FIG = ROOT / 'reports/figures/lab6_bootstrap.png'
B = 5000
SEED = 42
METRICS = ('macro_f1', 'pair_accuracy', 'detect_f1')


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def mcnemar(a_correct, b_correct):
    a, b = np.asarray(a_correct), np.asarray(b_correct)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else float(binomtest(only_b, n, 0.5).pvalue)
    return {'only_step4_correct': only_a, 'only_lab6_correct': only_b, 'p_value': p}


def pair_exact(rows):
    out = {}
    for pid, g in rows.groupby('pair_id'):
        v = g[g.variant == 'vulnerable'].iloc[0]
        c = g[g.variant == 'control'].iloc[0]
        out[pid] = v.pred == v.label and c.pred == 'SAFE'
    return pd.Series(out)


def pair_arrays(rows):
    """Per pair (sorted by pair_id): true label of the vulnerable file, both predictions."""
    v = rows[rows.variant == 'vulnerable'].set_index('pair_id').sort_index()
    c = rows[rows.variant == 'control'].set_index('pair_id').sort_index()
    return v.label.to_numpy(), v.pred.to_numpy(), c.pred.to_numpy()


def fast_metrics(lab, pv, pc):
    """Same metrics as run_app_experiments.app_metrics, on pair arrays."""
    y = np.r_[lab, np.full(len(lab), 'SAFE')]
    p = np.r_[pv, pc]
    yb, pb = y != 'SAFE', p != 'SAFE'
    tp = (yb & pb).sum()
    det_p = tp / pb.sum() if pb.sum() else 0.0
    det_r = tp / yb.sum() if yb.sum() else 0.0
    f1s = []
    for k in APP_CLASSES:
        t, q = y == k, p == k
        tpk = (t & q).sum()
        f1s.append(0.0 if tpk == 0 else 2 * tpk / (t.sum() + q.sum()))
    return {'macro_f1': float(np.mean(f1s)),
            'pair_accuracy': float(((pv == lab) & (pc == 'SAFE')).mean()),
            'detect_f1': float(0.0 if det_p + det_r == 0 else 2 * det_p * det_r / (det_p + det_r))}


def analyse(base, new):
    """base, new: DataFrames of the same files with columns pair_id, variant, label, pred."""
    rng = np.random.default_rng(SEED)
    point = {'step4': app_metrics(base, base.pred), 'lab6': app_metrics(new, new.pred)}
    ab, an = pair_arrays(base), pair_arrays(new)
    for m in METRICS:  # the fast version must agree with the project's metric code
        assert abs(fast_metrics(*ab)[m] - point['step4'][m]) < 1e-9, m
        assert abs(fast_metrics(*an)[m] - point['lab6'][m]) < 1e-9, m
    n_pairs = len(ab[0])
    samples = {m: {'step4': [], 'lab6': [], 'diff': []} for m in METRICS}
    for _ in range(B):
        idx = rng.integers(0, n_pairs, n_pairs)
        mb = fast_metrics(*(a[idx] for a in ab))
        mn = fast_metrics(*(a[idx] for a in an))
        for m in METRICS:
            samples[m]['step4'].append(mb[m])
            samples[m]['lab6'].append(mn[m])
            samples[m]['diff'].append(mn[m] - mb[m])
    boot = {}
    for m in METRICS:
        boot[m] = {}
        for k, v in samples[m].items():
            v = np.array(v)
            boot[m][k] = {'ci95': [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                          'mean': float(v.mean())}
        boot[m]['diff']['point'] = point['lab6'][m] - point['step4'][m]
        boot[m]['diff']['p_boot_diff_le_0'] = float((np.array(samples[m]['diff']) <= 0).mean())
    eb, en = pair_exact(base), pair_exact(new)
    n = len(eb)
    return {
        'n_files': len(base), 'n_pairs': n,
        'point': point,
        'bootstrap': boot,
        'mcnemar_files': mcnemar((base.pred == base.label).values, (new.pred == new.label).values),
        'mcnemar_pairs': mcnemar(eb.values, en.loc[eb.index].values),
        'wilson_pair_accuracy': {'step4': wilson(int(eb.sum()), n), 'lab6': wilson(int(en.sum()), n)},
    }


def main():
    res = json.loads(RES.read_text())
    chosen = res['chosen']
    cands = res['candidates']
    sets = {}
    for split in ('fresh_test', 'app_test'):
        sets[split] = (pd.DataFrame(cands['svm_v2'][split + '_predictions']),
                       pd.DataFrame(cands[chosen][split + '_predictions']))
    sets['pooled'] = tuple(pd.concat([sets['fresh_test'][i], sets['app_test'][i]]) for i in (0, 1))
    out = {'chosen': chosen, 'bootstrap_resamples': B, 'seed': SEED, 'method': __doc__.split('Methods')[1].strip(),
           'sets': {}}
    for name, (b, n) in sets.items():
        out['sets'][name] = r = analyse(b, n)
        f = r['bootstrap']['macro_f1']
        print(f'{name:10s} pairs={r["n_pairs"]:2d}  macroF1 step4={r["point"]["step4"]["macro_f1"]:.2f} '
              f'{np.round(f["step4"]["ci95"], 2)}  lab6={r["point"]["lab6"]["macro_f1"]:.2f} {np.round(f["lab6"]["ci95"], 2)}'
              f'  diff={f["diff"]["point"]:+.2f} {np.round(f["diff"]["ci95"], 2)} p_boot={f["diff"]["p_boot_diff_le_0"]:.3f}'
              f'  McNemar files p={r["mcnemar_files"]["p_value"]:.3f} pairs p={r["mcnemar_pairs"]["p_value"]:.3f}')

    # validation optimism: how many settings were compared on 9 pairs
    out['validation_note'] = {
        'n_candidate_settings_compared': sum(len(v) for v in res['search'].values()) + 3 * 2 * 3 * 6,
        'validation_pairs': 9,
        'chosen_validation_macro_f1': cands[chosen]['val']['macro_f1'],
        'chosen_fresh_test_macro_f1': cands[chosen]['fresh_test']['macro_f1'],
    }

    fig, axes = plt.subplots(1, len(METRICS), figsize=(13, 3.4), sharey=True)
    labels = list(sets)
    for ax, m in zip(axes, METRICS):
        for i, s in enumerate(labels):
            for j, (who, colour) in enumerate((('step4', '#8c8c8c'), ('lab6', '#1f77b4'))):
                ci = out['sets'][s]['bootstrap'][m][who]['ci95']
                pt = out['sets'][s]['point'][who][m]
                y = i + (j - 0.5) * 0.25
                ax.plot(ci, [y, y], color=colour, lw=2)
                ax.plot(pt, y, 'o', color=colour, label=('step 4' if who == 'step4' else 'Lab 6') if i == 0 else None)
        ax.set_title(m.replace('_', ' '))
        ax.set_xlim(-0.02, 1.02)
        ax.set_yticks(range(len(labels)), [f'{s}\n({out["sets"][s]["n_pairs"]} pairs)' for s in labels])
        ax.grid(axis='x', alpha=0.3)
    axes[0].legend(loc='lower right', fontsize=8)
    fig.suptitle('Point estimates and 95% paired-bootstrap intervals')
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    OUT.write_text(json.dumps(out, indent=2) + '\n', newline='\n')
    print('written', OUT.relative_to(ROOT), FIG.relative_to(ROOT))


if __name__ == '__main__':
    main()
