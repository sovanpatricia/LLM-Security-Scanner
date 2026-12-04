"""Lab 6: new improvements, chosen on validation, scored once on an untouched application.

Run from the repository root:  python experiments/run_lab6.py
Outputs: reports/lab6/results.json, reports/figures/lab6_*.png,
         models/scanner_model_v3.joblib (the chosen model)

PROTOCOL (fixed before any prediction on the fresh test application):
  Data. Training: Lab 3 synthetic snippets + target units of the validation
        applications (DVLA, streamlit-agent), real units weighted 5, as in step 4.
        Validation: leave-one-app-out on DVLA and streamlit-agent (9 pairs).
        Fresh test: LlamaIndex (run-llama/llama_index), 6 pairs, added on
        2026-12-04 and never used for any choice (data/pilot/splits.json).
        The step-3/4 test apps (Vanna, PandasAI) were already scored twice; they
        are scored again only for transparency and do not influence any choice.
  A. AST data-flow features (src/llmscan/flow.py) joined to the step-4 char
     n-gram SVM: grid over C and the weight of the flow block.
  B. Interpretable model on flow features + token TF-IDF (Logistic Regression).
  C. Calibration and alarm threshold: each family's best setting is wrapped in
     Platt (sigmoid) calibration; a function is flagged only when the
     calibrated probability of its non-SAFE label is at least tau. tau is
     chosen on validation. Calibration quality is measured with the expected
     calibration error (ECE) on validation units.
  Choice: highest validation macro-F1 over LLM02/LLM05/LLM06/SAFE, then pair
     accuracy, then detection F1. The step-4 model (svm_v2) is a candidate too,
     so a new model is chosen only if it beats it on validation.
  Test: one run after the choice. All candidates are scored on the fresh test;
     the chosen model's score is the Lab 6 result, the others are reported for
     transparency. Statistical analysis: see experiments/lab6_stats.py.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import FeatureUnion, Pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments'))
from llmscan.features import code_tokens, strip_comments  # noqa: E402
from llmscan.calibration import DecisionWithCalibratedConfidence  # noqa: E402
from llmscan.flow import FlowFeatures, adjust  # noqa: E402
from run_app_experiments import APP_CLASSES, app_metrics, key  # noqa: E402
from run_improvements import unit_table  # noqa: E402

OUT = ROOT / 'reports/lab6/results.json'
MODEL_OUT = ROOT / 'models/scanner_model_v3.joblib'
FIG = ROOT / 'reports/figures'
SEED = 42
REAL_WEIGHT = 5
TAUS = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7)


def _strip(X):
    return [strip_comments(c) for c in X]


def char_tfidf():
    return TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), sublinear_tf=True)


def token_tfidf():
    return TfidfVectorizer(tokenizer=code_tokens, token_pattern=None, lowercase=False, ngram_range=(1, 2),
                           sublinear_tf=True)


def make(family, hp, calibrated=False):
    clean = ('strip_comments', FunctionTransformer(_strip))
    if family == 'svm_v2':
        feats = char_tfidf()
        clf = LinearSVC(C=0.03, class_weight='balanced', random_state=SEED)
    elif family == 'flow_svm':
        feats = FeatureUnion([('chars', char_tfidf()), ('flow', FlowFeatures(hp['subset']))],
                             transformer_weights={'chars': 1.0, 'flow': hp['flow_weight']})
        clf = LinearSVC(C=hp['C'], class_weight='balanced', random_state=SEED)
    elif family == 'flow_logreg':
        feats = FeatureUnion([('tokens', token_tfidf()), ('flow', FlowFeatures(hp['subset']))],
                             transformer_weights={'tokens': 1.0, 'flow': hp['flow_weight']})
        clf = LogisticRegression(C=hp['C'], max_iter=5000, class_weight='balanced', random_state=SEED)
    else:
        raise ValueError(family)
    pipe = Pipeline([clean, ('features', feats), ('clf', clf)])
    return DecisionWithCalibratedConfidence(pipe) if calibrated else pipe


GRIDS = {
    'svm_v2': [{}],
    'flow_svm': [{'C': c, 'flow_weight': w, 'subset': s} for s in ('all', 'risk') for c in (0.03, 0.1)
                 for w in (0.1, 0.25, 0.5, 1.0)],
    'flow_logreg': [{'C': c, 'flow_weight': w, 'subset': s} for s in ('all', 'risk') for c in (1, 10)
                    for w in (0.25, 0.5, 1.0)],
}


def proba(model, codes):
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(codes)
    s = model.decision_function(codes)
    e = np.exp(s - s.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def unit_preds(model, codes, tau=0.0, stage=None):
    """Model decision per unit, its confidence, the alarm threshold and the second stage.

    Returns labels after threshold and second stage, the confidence of the model's
    own decision, and the model's decision before both (for calibration error).
    """
    p = proba(model, codes)
    classes = list(model.classes_)
    decided = list(model.predict(codes))
    conf = [float(row[classes.index(lab)]) for row, lab in zip(p, decided)]
    labels = ['SAFE' if lab != 'SAFE' and c < tau else lab for lab, c in zip(decided, conf)]
    if stage:
        labels = [adjust(lab, code, stage) for lab, code in zip(labels, codes)]
    return labels, conf, decided


def file_preds(files, units, labels, conf):
    u = units.assign(pred=labels, conf=conf)
    out = []
    for row_id in files.id:
        g = u[u.row_id == row_id]
        risky = g[g.pred != 'SAFE']
        out.append('SAFE' if risky.empty else risky.sort_values('conf').iloc[-1].pred)
    return out


def fit(model, synth, real):
    train = pd.concat([synth[['code', 'label']], real[['code', 'label']]])
    w = np.r_[np.ones(len(synth)), np.full(len(real), float(REAL_WEIGHT))]
    if isinstance(model, DecisionWithCalibratedConfidence):
        return model.fit(list(train.code), list(train.label), sample_weight=w)
    return model.fit(list(train.code), list(train.label), clf__sample_weight=w)


def ece(conf, decided, labels, bins=10):
    """Expected calibration error of the confidence in the model's own decision."""
    conf = np.asarray(conf)
    correct = np.array(decided) == np.array(labels)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def loao(family, hp, synth, val, vunits, calibrated=False, taus=(0.0,), stage=None):
    """Leave-one-app-out validation; returns file predictions per tau and unit probabilities."""
    preds = {t: pd.Series(index=val.index, dtype=object) for t in taus}
    confs, decided_all, unit_labels = [], [], []
    for held in sorted(val.group.unique()):
        model = fit(make(family, hp, calibrated), synth, vunits[vunits.group != held])
        hu, hf = vunits[vunits.group == held], val[val.group == held]
        for t in taus:
            labels, conf, decided = unit_preds(model, list(hu.code), t, stage)
            preds[t].loc[hf.index] = file_preds(hf, hu, labels, conf)
        confs += conf
        decided_all += decided
        unit_labels += list(hu.label)
    return {t: list(s.loc[val.index]) for t, s in preds.items()}, confs, decided_all, unit_labels


def confusion_fig(rows_by_model, path, title):
    cols = APP_CLASSES + ['other']
    fig, axes = plt.subplots(1, len(rows_by_model), figsize=(4.2 * len(rows_by_model), 3.8))
    for ax, (name, rows) in zip(np.atleast_1d(axes), rows_by_model.items()):
        m = np.zeros((len(APP_CLASSES), len(cols)), int)
        for y, p in zip(rows.label, rows.pred):
            m[APP_CLASSES.index(y), cols.index(p if p in APP_CLASSES else 'other')] += 1
        ax.imshow(m, cmap='Blues')
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, m[i, j], ha='center', va='center', color='white' if m[i, j] > m.max() / 2 else 'black')
        ax.set_xticks(range(len(cols)), cols)
        ax.set_yticks(range(len(APP_CLASSES)), APP_CLASSES)
        ax.set_xlabel('predicted')
        ax.set_ylabel('true')
        ax.set_title(name)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    synth = pd.concat([pd.read_csv(ROOT / 'data/dataset.csv'), pd.read_csv(ROOT / 'data/val_newstyle.csv')])
    app = pd.read_csv(ROOT / 'data/appset.csv')
    units = unit_table(app)
    val = app[app.split == 'app_validation']
    vunits = units[units.split == 'app_validation']
    res = {'protocol': __doc__.split('PROTOCOL')[1].strip(), 'search': {}, 'candidates': {}}

    # A + B: uncalibrated grids
    best = {}
    for family, grid in GRIDS.items():
        rows = []
        for hp in grid:
            preds, _, _, _ = loao(family, hp, synth, val, vunits)
            m = app_metrics(val, preds[0.0])
            rows.append({'hp': hp, 'val': m})
            print(f'{family:12s} {hp} F1={m["macro_f1"]:.3f} pair={m["pair_accuracy"]:.2f} detF1={m["detect_f1"]:.2f}')
        res['search'][family] = rows
        best[family] = max(rows, key=lambda r: key(r['val']))

    # C: calibration + threshold, and D: symbolic second stage, on each family's best setting
    res['calibration'] = {}
    for family in GRIDS:
        hp = best[family]['hp']
        _, raw_c, raw_d, ulabels = loao(family, hp, synth, val, vunits)
        _, cal_c, cal_d, _ = loao(family, hp, synth, val, vunits, calibrated=True)
        res['calibration'][family] = {'ece_val_units_uncalibrated': ece(raw_c, raw_d, ulabels),
                                      'ece_val_units_calibrated': ece(cal_c, cal_d, ulabels)}
        print(f'{family:12s} ECE on validation units {res["calibration"][family]["ece_val_units_uncalibrated"]:.3f}'
              f' -> {res["calibration"][family]["ece_val_units_calibrated"]:.3f} after calibration')
        for calibrated in (False, True):
            for stage in (None, 'veto', 'veto_confirm'):
                taus = TAUS if calibrated else (0.0,)
                preds, _, _, _ = loao(family, hp, synth, val, vunits, calibrated=calibrated, taus=taus, stage=stage)
                scored = [(app_metrics(val, preds[t]), t) for t in taus]
                m, tau = max(scored, key=lambda s: key(s[0]))
                name = family + ('+cal' if calibrated else '') + (f'+{stage}' if stage else '')
                res['candidates'][name] = {'family': family, 'hp': hp, 'calibrated': calibrated, 'tau': tau,
                                           'stage': stage, 'val': m}
                if calibrated:
                    res['candidates'][name]['val_by_tau'] = {str(t): s for s, t in scored}
                print(f'{name:28s} tau={tau} F1={m["macro_f1"]:.3f} pair={m["pair_accuracy"]:.2f} '
                      f'detF1={m["detect_f1"]:.2f}')

    # choice on validation only
    chosen = max(res['candidates'], key=lambda n: key(res['candidates'][n]['val']))
    res['chosen'] = chosen
    print('CHOSEN ON VALIDATION:', chosen, res['candidates'][chosen]['hp'], 'tau', res['candidates'][chosen]['tau'])
    if '--validate-only' in sys.argv:
        return

    # ---- single test run (after the choice) ----
    finals = {}
    for name, cand in res['candidates'].items():
        model = fit(make(cand['family'], cand['hp'], cand['calibrated']), synth, vunits)
        finals[name] = model
        for split in ('fresh_test', 'app_test'):
            files, fu = app[app.split == split], units[units.split == split]
            labels, conf, _ = unit_preds(model, list(fu.code), cand['tau'], cand['stage'])
            preds = file_preds(files, fu, labels, conf)
            cand[split] = app_metrics(files, preds)
            cand[split + '_predictions'] = files.assign(pred=preds)[
                ['id', 'pair_id', 'group', 'form', 'variant', 'label', 'pred']].to_dict(orient='records')
    joblib.dump(finals[chosen], MODEL_OUT)
    res['final_fresh_test'] = res['candidates'][chosen]['fresh_test']
    for name, cand in res['candidates'].items():
        f, a = cand['fresh_test'], cand['app_test']
        print(f'{name:16s} val={cand["val"]["macro_f1"]:.3f} | fresh F1={f["macro_f1"]:.3f} pair={f["pair_accuracy"]:.2f} '
              f'detP={f["detect_precision"]:.2f} detR={f["detect_recall"]:.2f} | old-test F1={a["macro_f1"]:.3f} '
              f'pair={a["pair_accuracy"]:.2f}')

    # flow feature weights of the chosen model, if linear and uncalibrated
    model = finals[chosen]
    model = getattr(model, 'decider_', model)
    clf = model.named_steps['clf']
    if hasattr(clf, 'coef_') and 'flow' in dict(getattr(model.named_steps['features'], 'transformer_list', [])):
        names = model.named_steps['features'].get_feature_names_out()
        idx = [i for i, n in enumerate(names) if n.startswith('flow__')]
        top = {}
        for ci, cls in enumerate(clf.classes_):
            w = clf.coef_[ci, idx]
            order = np.argsort(-w)[:5]
            top[cls] = [(names[idx[i]].split('flow:')[-1], round(float(w[i]), 3)) for i in order if w[i] > 0]
        res['chosen_top_flow_features'] = top

    for split, title in (('fresh_test', 'Fresh test (LlamaIndex)'), ('app_test', 'Earlier test apps (Vanna, PandasAI)')):
        rows = {n: pd.DataFrame(res['candidates'][n][split + '_predictions']) for n in ('svm_v2', chosen)}
        if chosen == 'svm_v2':
            rows = {'svm_v2 (step 4, chosen)': rows['svm_v2']}
        else:
            rows = {'step 4: svm_v2': rows['svm_v2'], f'Lab 6: {chosen}': rows[chosen]}
        confusion_fig(rows, FIG / f'lab6_confusion_{split}.png', title)
    res['seconds'] = round(time.perf_counter() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2, default=float) + '\n', newline='\n')
    print('written', OUT.relative_to(ROOT), f'in {res["seconds"]} s')


if __name__ == '__main__':
    main()
