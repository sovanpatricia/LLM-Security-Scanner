"""Train and save the Lab 6 model bundle used by the scanner.

Run from the repository root:  python experiments/save_lab6_model.py
Output: models/scanner_model_v3.joblib

The bundle is a dict:
  model    llmscan.calibration.DecisionWithCalibratedConfidence around the model
           chosen in experiments/run_lab6.py (char 2-4-grams + AST flow features,
           risk subset, weight 0.25, Linear SVM C=0.03). Its decisions are those of
           the chosen model; predict_proba gives Platt-calibrated confidences.
  stage    the symbolic second stage applied to every prediction ("veto_confirm")
  tau      alarm threshold on the calibrated confidence (0.0, chosen on validation)
  version, trained_on, chosen_in   provenance
Training data: synthetic snippets + target functions of the validation
applications (real functions weighted 5), as in run_lab6.py. No test data.
The script checks that the bundle's decisions equal those of the plain chosen
model on all application functions.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments'))
from run_improvements import unit_table  # noqa: E402
from run_lab6 import fit, make  # noqa: E402

OUT = ROOT / 'models/scanner_model_v3.joblib'
RESULTS = ROOT / 'reports/lab6/results.json'


def main():
    res = json.loads(RESULTS.read_text())
    cand = res['candidates'][res['chosen']]
    synth = pd.concat([pd.read_csv(ROOT / 'data/dataset.csv'), pd.read_csv(ROOT / 'data/val_newstyle.csv')])
    units = unit_table(pd.read_csv(ROOT / 'data/appset.csv'))
    vunits = units[units.split == 'app_validation']
    bundle_model = fit(make(cand['family'], cand['hp'], calibrated=True), synth, vunits)
    plain = fit(make(cand['family'], cand['hp'], calibrated=False), synth, vunits)
    codes = list(units.code)
    assert (np.asarray(bundle_model.predict(codes)) == np.asarray(plain.predict(codes))).all()
    bundle = {
        'model': bundle_model,
        'stage': cand['stage'],
        'tau': cand['tau'],
        'version': 'lab6-v3',
        'chosen_in': 'experiments/run_lab6.py -> reports/lab6/results.json: ' + res['chosen'],
        'hyperparameters': cand['hp'],
        'trained_on': 'synthetic (data/dataset.csv, data/val_newstyle.csv) + validation apps '
                      '(DVLA, streamlit-agent) target functions, weight 5',
    }
    joblib.dump(bundle, OUT)
    print('saved', OUT.relative_to(ROOT), 'stage', cand['stage'], 'tau', cand['tau'])


if __name__ == '__main__':
    main()
