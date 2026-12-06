# LLM Security Scanner (MIRPR 2026-2027)

Detects OWASP Top 10 for LLM Applications (2025) risks in Python and TypeScript code
that integrates large language models. The project has four stages so far:

1. **Synthetic snippets (Lab 3).** An intelligent algorithm trained on a small,
   generated dataset of short functions.
2. **Real application code.** A labelled set of vulnerable / repaired file pairs cut from
   five open-source LLM applications, used to check whether the scanner works on real code.
3. **Improvements (step 4).** Function-level analysis, real examples in training,
   hyperparameter tuning, regularization, ensembles and a small neural network, compared on
   performance, size/speed and explainability.
4. **New improvements and statistical analysis (Lab 6).** Data-flow features from the
   syntax tree, a symbolic second stage, calibrated confidences, a new untouched test
   application (LlamaIndex) and bootstrap / McNemar analysis of the results.

## Repository structure

The repository has two main folders:

```
report/   the reports (LaTeX sources, PDFs and the figures they use)
code/     everything else: data, source code, experiments, models, results, tests
```

- `report/MIRPR_report.tex`: the condensed final report, following the course template
  (title page, abstract, contents; approach X + Y + Z; comparative results table).
- `report/lab3_report.tex`, `report/lab3_report.pdf`: the full lab-by-lab report
  (sections 1-5: synthetic data; section 6: real application code; section 7:
  improvements; section 8: Lab 6). Kept unchanged apart from the figure paths.
- `report/step5_report.tex`, `report/step5_report.pdf`: what was done for step 5,
  requirement by requirement (improvements, integration, video, results, slides).
- `report/figures/`: copies of the figures from `code/reports/figures/` used by the
  reports, so the `report/` folder compiles on its own (`pdflatex`, twice).

## Layout of `code/`

```
data/
  build_dataset.py        development set (199 snippets, 59 templates)
  build_val_newstyle.py   new-style validation set (63 snippets, 35 templates)
  build_testset.py        final synthetic test set (54 snippets, 32 templates)
  dataset.csv, val_newstyle.csv, testset.csv
  pilot/cases/            30 real-code cases: vulnerable.py + control.py + case.json each
  pilot/splits.json       split by application (validation: DVLA, streamlit-agent;
                          test: Vanna, PandasAI; fresh test: LlamaIndex)
  pilot/README.md         annotation guide for case.json
  build_appset.py         builds appset.csv (60 files) from the cases
src/llmscan/
  rules.py                34 hand-written regex rules (baseline)
  features.py             comment stripping, code tokenizer, rule-hit features
  models.py               the learned models and their hyperparameter grids
  units.py                splits a file into functions, methods and assignments (step 4)
  flow.py                 AST data-flow features and the symbolic second stage (Lab 6)
  calibration.py          model decision + Platt-calibrated confidence (Lab 6)
  context.py              context extraction for the real-code cases
  scan.py                 the scanner: Scanner class (Python API) and command line
experiments/
  run_experiments.py      Lab 3: tuning and choice on validation, one final test
  run_app_experiments.py  evaluation on real application code
  pilot/check_*.py        simulated attacks: each case is exploitable only in vulnerable.py
  pilot/eda_appset.py     exploratory analysis of the real-code dataset
  run_improvements.py     step 4, part 1: function-level input, real examples in training
  run_ensembles.py        step 4, part 2: soft voting, bagging, boosting, rules + model
  run_tuning.py           step 4, part 3: wider grids, L1/L2, MLP (Adam vs SGD)
  run_c_check.py          step 4, part 3b: SVM regularization below C = 0.03
  run_final_analysis.py   step 4, part 4: three-criteria comparison, choice, single test run
  save_final_model.py     saves the model chosen in step 4
  plot_step4.py           step-3 vs step-4 confusion matrices
reports/
  results.json, eda.json  Lab 3 results
  pilot/                  real-code and step-4 results (app_results.json,
                          improvements_part*.json, final_analysis.json, ...)
  figures/                all figures (copies used by the report are in ../report/figures)
models/
  scanner_model.joblib     Lab 3 model (TF-IDF + Logistic Regression)
  scanner_model_v2.joblib  step-4 model (char n-grams + Linear SVM)
  scanner_model_v3.joblib  Lab 6 bundle used by scan.py: char n-grams + AST flow features +
                           Linear SVM, calibrated confidence, AST second stage
examples/
  vulnerable_app.py       small deliberately vulnerable app for the demo
docs/
  scanner_api.md          JSON format of the scanner, for the interface team
  meetings/               meeting minutes
tests/
  test_scanner.py         scanner tests
```

## Run

All commands run from the `code/` folder:

```bash
cd code
pip install -r requirements.txt

# Lab 3 (synthetic data)
python experiments/run_experiments.py

# Real application code
python data/build_appset.py
python experiments/pilot/check_variant_cases.py     # simulated attacks on the variant cases
python experiments/run_app_experiments.py

# Step 4 (improvements); every choice is made on the validation applications
python experiments/run_improvements.py
python experiments/run_ensembles.py
python experiments/run_tuning.py
python experiments/run_c_check.py
python experiments/run_final_analysis.py   # also scores the test applications
python experiments/save_final_model.py
python experiments/plot_step4.py

# Lab 6 (new improvements); choices on validation, one run on the fresh test (LlamaIndex)
python data/build_appset.py
python experiments/pilot/check_llamaindex_cases.py   # simulated attacks (needs sqlalchemy)
python experiments/run_lab6.py                        # about 1 minute
python experiments/lab6_stats.py                      # bootstrap intervals, McNemar
python experiments/save_lab6_model.py                 # model bundle used by the scanner
python experiments/eval_scanner.py                    # the real scanner on whole files
python -m unittest discover -s tests -v               # scanner tests

# Scanner
PYTHONPATH=src python -m llmscan.scan examples/vulnerable_app.py
PYTHONPATH=src python -m llmscan.scan path/to/your/repo --format json
```

All scripts run from the `code/` folder, use fixed seeds and finish in seconds to a few
minutes on a laptop CPU. The scanner exits with code 1 when it reports findings, so it can
fail a CI job.

## Results

### Lab 3: synthetic snippets (macro-F1 over 9 classes)

Chosen on the new-style validation set, retrained on dev + validation, scored once on the
final test set.

| Model | Validation (used to choose) | Final test |
| --- | --- | --- |
| **TF-IDF tokens + Logistic Regression (chosen)** | **0.65** | **0.58** |
| TF-IDF char n-grams + Linear SVM | 0.64 | 0.64 |
| TF-IDF tokens + Random Forest | 0.40 | 0.39 |
| Hybrid: TF-IDF + rule hits + LogReg | 0.28 | 0.57 |
| Rules (baseline) | 0.18 | 0.28 |

### Real application code: before and after the improvements

Test applications Vanna and PandasAI (30 files, 15 vulnerable/repaired pairs). Macro-F1
over LLM02, LLM05, LLM06 and SAFE; *pair accuracy* = the vulnerable file gets its exact
label **and** its repaired version gets SAFE.

| Model | Macro-F1 | Pair accuracy | False alarms on safe files |
| --- | --- | --- | --- |
| Before (char SVM on whole files, synthetic training) | 0.27 | 0.07 (1/15) | 13/15 |
| **After step 4 (char SVM v2, chosen on validation)** | **0.46** | **0.40 (6/15)** | **6/15** |

The step-4 model reads single functions instead of whole files, is trained on the synthetic
data plus real functions from the validation applications (leave-one-app-out during
validation), and uses a stronger regularization (C = 0.03). It still misses data-leak cases
(LLM02), and the test applications had already been used once in the earlier evaluation;
see section 7 of `report/lab3_report.pdf` for all limitations.

### Lab 6: new improvements on an untouched application

Vanna and PandasAI had been scored twice, so Lab 6 adds a new test application,
LlamaIndex (6 pairs: LLM02, LLM05, LLM06), fixed before any Lab 6 training. Everything was
chosen on the validation applications; the fresh test was scored once.

| Model | Validation macro-F1 | Fresh test macro-F1 | Fresh pair accuracy | Fresh detection recall |
| --- | --- | --- | --- | --- |
| Step 4 (char SVM v2) | 0.64 | 0.33 | 0.17 (1/6) | 0.67 |
| **Lab 6: char SVM + AST flow features + veto/confirm (chosen)** | **0.87** | **0.54** | **0.50 (3/6)** | **1.00** |

95% paired-bootstrap interval of the macro-F1 gain on the fresh test: +0.21 [+0.01, +0.43];
exact McNemar test on files p = 0.25 (3 files fixed, none broken), so the direction is
consistent but not significant with 12 files. On Vanna + PandasAI (seen before) macro-F1
rises 0.46 to 0.56 but pair accuracy falls 0.40 to 0.27. Calibration lowers the calibration
error but no alarm threshold helped. LLM02 is still not recognised. Details: section 8 of
`report/lab3_report.pdf`, `code/reports/lab6/results.json`, `code/reports/lab6/stats.json`.

## Using the scanner from the interface

The scanner uses the Lab 6 model. It splits each file into functions, scores every one,
applies the syntax-tree second stage and returns findings with line ranges, a calibrated
confidence, the evidence and a suggested fix. The interface can call it in-process
(`from llmscan.scan import Scanner`) or run `python -m llmscan.scan <path> --format json`.
The JSON format and all fields are documented in [`code/docs/scanner_api.md`](code/docs/scanner_api.md).

Scanned like a user's file (every function, no knowledge of where the problem is,
`experiments/eval_scanner.py`), results are lower than in the experiments above, which
score only the functions around the changed lines:

| Whole-file scan | Vanna + PandasAI macro-F1 | LlamaIndex macro-F1 | LlamaIndex detection precision / recall |
| --- | --- | --- | --- |
| Step-4 model | 0.36 | 0.10 | 0.50 / 1.00 |
| **Lab 6 scanner** | **0.53** | **0.30** | 0.50 / 1.00 |

Both flag every LlamaIndex file, vulnerable or not: some other function in each file
always looks risky. Findings should be shown as "to review", sorted by confidence.
(These case files are excerpts with their library imports cut, so this evaluation uses
`--all-files`; see below.)

The scanner only scans files that look like LLM code: they import, call or lie inside an
LLM or agent library (OpenAI, Anthropic, LangChain, LlamaIndex, Hugging Face, Ollama, ...),
or name an LLM or a prompt. Other files (for example `def add(a, b): return a + b`) are
skipped and listed in `skipped_files`, so ordinary code never fails a CI check. Use
`--all-files` to scan everything. The model was saved with scikit-learn 1.9.1; with another
version, run `python experiments/save_lab6_model.py` once to rebuild it and silence the
version warning.

## Data and licenses

The synthetic snippets are generated from templates that reproduce patterns from the OWASP
LLM Top 10, framework documentation and public CVEs; they contain no real user data. The
real-code cases are excerpts of open-source applications (Apache-2.0 or MIT); each case
folder keeps the upstream URL, commit and license in its `case.json`.
