"""Evaluate the real scanner (every function of a file, no knowledge of where the pair differs).

Run from the repository root:  python experiments/eval_scanner.py
Output: reports/lab6/scanner_eval.json

The experiments of steps 4 and Lab 6 score only the functions around the lines where
the vulnerable and control files differ ("oracle units"). The scanner does not know
that: it scores every function, method and assignment of a file. Here each file of
data/appset.csv is scanned like a user's file; the file's label is the category of its
most confident finding, or SAFE when there is none. Same metrics as before.
This is a description of the integrated tool, not a model choice: nothing is tuned here.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments'))
from llmscan.scan import Scanner  # noqa: E402
from run_app_experiments import app_metrics  # noqa: E402

OUT = ROOT / 'reports/lab6/scanner_eval.json'
MODELS = {
    'step4_v2 (model only)': ROOT / 'models/scanner_model_v2.joblib',
    'lab6_v3 (model + AST stage)': ROOT / 'models/scanner_model_v3.joblib',
}


def file_label(report):
    if not report['findings']:
        return 'SAFE'
    return max(report['findings'], key=lambda f: f['confidence'])['category']


def main():
    app = pd.read_csv(ROOT / 'data/appset.csv')
    out = {'method': __doc__.strip(), 'models': {}}
    for name, path in MODELS.items():
        try:
            # The case files are excerpts whose library imports were cut, so the LLM-file
            # gate of the scanner is switched off here (all_files=True).
            scanner = Scanner(path, all_files=True)
        except Exception as exc:
            out['models'][name] = {'error': f'{type(exc).__name__}: {exc}'}
            print(name, 'could not be loaded:', exc)
            continue
        preds = [file_label(scanner.scan_source(code, filename=f'{i}.py')) for i, code in zip(app.id, app.code)]
        rows = app.assign(pred=preds)
        res = out['models'][name] = {}
        for split in ('app_validation', 'app_test', 'fresh_test'):
            r = rows[rows.split == split]
            res[split] = app_metrics(r, r.pred)
            m = res[split]
            print(f'{name:28s} {split:15s} F1={m["macro_f1"]:.2f} pair={m["pair_accuracy"]:.2f} '
                  f'detP={m["detect_precision"]:.2f} detR={m["detect_recall"]:.2f}')
        res['fresh_test_predictions'] = rows[rows.split == 'fresh_test'][['id', 'label', 'pred']].to_dict('records')
    OUT.write_text(json.dumps(out, indent=2) + '\n', newline='\n')
    print('written', OUT.relative_to(ROOT))


if __name__ == '__main__':
    main()
