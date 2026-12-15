# Scanner API (for the user-interface team)

The scanner is a Python package in `src/llmscan`. It needs Python 3.10+ and the packages in
`requirements.txt` (scikit-learn, numpy, scipy, joblib). It never runs the code it scans:
files are only parsed. All paths and commands in this document are relative to the
`code/` folder of the repository (run them from there).

## Three ways to call it

**1. Python, in the same process (recommended for an extension backend or a server)**

```python
import sys; sys.path.insert(0, "path/to/LLM-Security-Scanner/src")
from llmscan.scan import Scanner

scanner = Scanner()                       # loads models/scanner_model_v3.joblib once (~1 s)
report = scanner.scan_path("path/to/repo")            # a file or a folder
report = scanner.scan_source(editor_text, filename="app.py")   # unsaved editor buffer
```

`Scanner(model_path=..., min_confidence=0.0, all_files=False)`: `min_confidence` hides
findings whose calibrated confidence is lower (0.0 shows everything).

**Which files are scanned.** By default only files that look like LLM code are scanned: they
import or `require` an LLM/agent library (`openai`, `anthropic`, `langchain*`, `llama_index`,
`transformers`, `ollama`, `litellm`, ... see `LLM_LIBRARIES` in `scan.py`), lie inside such a
library's folder (e.g. `vanna/base/base.py`), call a well-known LLM API
(`chat.completions.create`, `messages.create`, ...), or name an LLM or a prompt in their code
(`llm`, `submit_prompt`, `system_prompt`, ...). Every other file, such as
`def add(a, b): return a + b`, is skipped and listed in `skipped_files`, so ordinary code
never fails a CI check. `all_files=True` (CLI `--all-files`) scans every file.

**2. Command line, JSON on stdout (recommended for a VS Code extension that spawns a process)**

```
python -m llmscan.scan <file-or-folder> --format json [--min-confidence 0.5] [--all-files]
```

Run with `PYTHONPATH=src` (PowerShell: `$env:PYTHONPATH="src"`). Exit codes: `0` no
findings (also when every file was skipped as non-LLM code), `1` findings, `2` the path
does not exist. A warning goes to stderr when the
folder has no code files.

**3. Command line, Markdown** (`--format md`, the default) for people and CI logs.

## Report format (`schema_version` 1.1)

```json
{
  "schema_version": "1.1",
  "tool": "llmscan",
  "model": {"version": "lab6-v3", "path": "models/scanner_model_v3.joblib",
            "second_stage": "veto_confirm", "threshold": 0.0, "min_confidence": 0.0,
            "all_files": false},
  "target": "examples/vulnerable_app.py",
  "summary": {"files_scanned": 1, "files_skipped_no_llm": 0, "units_scanned": 3, "findings": 3,
              "by_category": {"LLM01": 1, "LLM05": 1, "LLM07": 1}},
  "findings": [
    {
      "file": "vulnerable_app.py",
      "start_line": 24, "end_line": 29,
      "context_lines": [[8, 8]],
      "unit": "run_task", "unit_kind": "function",
      "category": "LLM05", "risk": "Improper output handling",
      "confidence": 0.72,
      "decided_by": "model",
      "model_label": "LLM05",
      "evidence": ["model-written text reaches exec/eval/subprocess",
                   "code is executed on the host without a sandbox"],
      "rules_agree": ["..."],
      "fix": "Treat model output as untrusted: no eval/exec/shell, parameterised SQL, escape HTML.",
      "snippet": "def run_task(task):"
    }
  ],
  "scorecard": {"LLM01": "FAIL", "LLM02": "PASS", "...": "..."},
  "skipped_files": [],
  "errors": []
}
```

| Field | Meaning |
| --- | --- |
| `file` | Path relative to the scanned folder (or the file name, or the `filename` given to `scan_source`). |
| `start_line`, `end_line` | 1-based, inclusive lines of the function, method or assignment to highlight. |
| `context_lines` | Line ranges of module/class constants that were read together with this function (for example a `SYSTEM_PROMPT` or `SAMPLE_ROWS` constant); the problem may be there. |
| `unit`, `unit_kind` | Name (`Class.method` for methods) and kind: `function`, `method`, `assign`, `class_assign`, `declaration` (TypeScript), `module` (file that does not parse). |
| `category`, `risk` | OWASP LLM Top 10 (2025) id and name: LLM01, LLM02, LLM03, LLM05, LLM06, LLM07, LLM08, LLM10. |
| `confidence` | Platt-calibrated probability of `category`, 0 to 1. Useful for sorting; on our validation data a threshold did not improve results, so all findings are shown by default. |
| `decided_by` | `model`: the classifier's label. `ast_confirmed`: the classifier said SAFE, but the syntax tree shows unguarded risk for exactly this category. (`ast_veto` and `below_threshold` remove a finding, so they do not appear in the list.) |
| `model_label` | What the classifier alone predicted. |
| `evidence` | Plain-English reasons found in the syntax tree (Python only; may be empty). Good for a tooltip. |
| `rules_agree` | Hand-written regex rules of the same category that also match. |
| `fix` | One-line suggested fix for the category. |
| `snippet` | First line of the unit. |
| `scorecard` | `FAIL` for each category with at least one finding, else `PASS`. |
| `model.path` | Model file, relative to the repository (only the file name if the model lives elsewhere). |
| `files_scanned`, `files_skipped_no_llm` | Files scored, and files skipped because they do not look like LLM code. |
| `skipped_files` | The skipped files (paths as in `file`). |
| `errors` | Files that could not be read or scanned; the rest of the scan continues. |

Changes from schema 1.0: added `model.all_files`, `summary.files_skipped_no_llm` and
`skipped_files`; `model.path` is relative instead of absolute. No field was removed or renamed.

One function gets at most one category (the most likely one).

## Performance

Loading the model takes about a second; scanning is a few milliseconds per function on a
laptop CPU, so a whole repository of a few thousand functions takes seconds. Create one
`Scanner` and reuse it (for example, re-scan the editor buffer on save).

## Known limits to show in the interface

- Expect false alarms: on real application files the scanner flags most files that use an
  LLM (see `reports/lab6/scanner_eval.json`). Present findings as "review this", not as
  proven vulnerabilities; sort by `confidence`.
- Data leaks to the model (LLM02) are rarely recognised.
- The syntax-tree analysis looks at one function at a time; it does not follow calls into
  other functions or files. TypeScript gets the classifier only.

## The model file and scikit-learn versions

`models/scanner_model_v3.joblib` is a pickle saved with scikit-learn 1.9.1. Another
scikit-learn version loads it with an `InconsistentVersionWarning` (we only tested 1.9.1). To remove the warning,
rebuild the model on your machine (about a minute):

```
python experiments/save_lab6_model.py
```

## Tests

```
python -m unittest discover -s tests -v
```
