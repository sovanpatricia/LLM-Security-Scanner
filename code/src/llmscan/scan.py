"""LLM security scanner: find OWASP LLM Top 10 risks in Python (and TypeScript) code.

Command line:
    python -m llmscan.scan <file-or-folder> [--format md|json] [--min-confidence 0.0]
                           [--all-files] [--model models/scanner_model_v3.joblib]

Python API (for the user interface or any other integration):
    from llmscan.scan import Scanner
    scanner = Scanner()                      # loads the model once
    report = scanner.scan_path("my_repo")    # dict, JSON-serialisable (schema: docs/scanner_api.md)
    report = scanner.scan_source(code, filename="app.py")

How a file is scanned (Lab 6 pipeline):
  0. Only files that look like LLM code are scanned: they import, call or lie
     inside an LLM/agent library, or name an LLM or a prompt in an identifier (not in strings
     or comments; see LLM_LIBRARIES);
     other files are listed in "skipped_files". --all-files /
     Scanner(all_files=True) scans every file.
  1. Python is split into functions, methods and module/class assignments
     (llmscan.units). Each function is scored together with the module or class
     constants it uses, as in training. TypeScript/JavaScript is split into
     top-level declarations.
  2. The Lab 6 model (char n-grams + AST data-flow features + Linear SVM) predicts
     an OWASP category or SAFE, with a Platt-calibrated confidence.
  3. A symbolic second stage reads the syntax tree: an alarm is dropped when the
     protection for its category is present (read-only database, SELECT allowlist,
     sandbox without host fallback, parameterised SQL, defaults that keep data away
     from the model) and a SAFE prediction is raised when exactly one category has
     unguarded risk evidence.
Every finding carries the line range, the confidence, how it was decided and the
AST evidence, so the interface can explain it.
"""
import argparse
import ast
import io
import json
import re
import sys
import tokenize
from pathlib import Path

import joblib
import numpy as np

from .flow import adjust, features
from .rules import rule_hits
from .units import function_units

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "scanner_model_v3.joblib"
CODE_SUFFIXES = {".py", ".ts", ".tsx", ".js", ".jsx"}
SKIP_DIRS = {"node_modules", ".git", ".venv", "venv", "__pycache__", "site-packages", ".idea"}
SCHEMA_VERSION = "1.1"

# A file is scanned only if it looks like LLM code: it imports or requires one of these
# LLM/agent libraries, lies inside one of them (e.g. vanna/base/base.py), calls a well-known
# LLM API, or has an identifier with the word llm or prompt (llm, self.llm, submit_prompt,
# LLMPredictor; not fullmatch, and never inside strings or comments). Ordinary code such as
# `def add(a, b): return a + b` is skipped and never reported. Use all_files=True
# (--all-files) to scan everything.
LLM_LIBRARIES = (
    "openai", "anthropic", "langchain", "langchain_core", "langchain_community", "langchain_openai",
    "langchain_experimental", "langgraph", "llama_index", "llama_cpp", "transformers", "huggingface_hub",
    "google.generativeai", "google.genai", "vertexai", "cohere", "mistralai", "ollama", "litellm", "groq",
    "together", "replicate", "vllm", "guidance", "dspy", "haystack", "semantic_kernel", "autogen",
    "crewai", "instructor", "vanna", "pandasai", "chromadb", "pinecone", "weaviate", "qdrant_client",
    "sentence_transformers", "smolagents", "pydantic_ai",
    # JavaScript / TypeScript packages
    "@anthropic-ai/sdk", "ai", "@ai-sdk", "@langchain", "llamaindex", "@google/generative-ai",
    "@mistralai", "cohere-ai", "groq-sdk",
)
_PY_IMPORT = re.compile(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+(?:\s*,\s*[\w.]+)*))", re.M)
_JS_IMPORT = re.compile(r"""(?:from\s+|require\(\s*|import\(\s*)["']([^"']+)["']""")
_LLM_CALL = re.compile(r"chat\.completions\.create|messages\.create|generate_content|\.completions\.create|"
                       r"invoke_model|ChatCompletion|InferenceClient")
_LLM_SERVICE = re.compile(r"""["'][^"'\n]*bedrock-runtime[^"'\n]*["']""")  # boto3.client("bedrock-runtime")
_LLM_WORDS = {"llm", "llms", "prompt", "prompts"}
_JS_STRINGS_COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/|`(?:\\.|[^`\\])*`|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'",
                                  re.S)


def _words(identifier):
    """Words of an identifier: submit_prompt -> submit, prompt; LLMPredictor -> llm, predictor."""
    out = []
    for part in identifier.split("_"):
        out += re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", part)
    return [w.lower() for w in out]


def _python_identifiers(src):
    """Names in the code itself (variables, attributes, arguments, definitions, imports, keywords);
    strings and comments are ignored. Falls back to the tokenizer if the file does not parse."""
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        names = []
        try:
            for tok in tokenize.generate_tokens(io.StringIO(src).readline):
                if tok.type == tokenize.NAME:
                    names.append(tok.string)
        except (tokenize.TokenError, IndentationError, SyntaxError):
            pass
        return names
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
        elif isinstance(node, ast.arg):
            names.append(node.arg)
        elif isinstance(node, ast.keyword) and node.arg:
            names.append(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.alias):
            names += node.name.split(".") + ([node.asname] if node.asname else [])
        elif isinstance(node, ast.ImportFrom) and node.module:
            names += node.module.split(".")
    return names


def _blank_spans(src, spans):
    lines = src.splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    chars = list(src)
    for (r1, c1), (r2, c2) in spans:
        for i in range(starts[r1 - 1] + c1, starts[r2 - 1] + c2):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)


def _python_code_only(src):
    """The source with comments and string contents blanked, so `# call generate_content
    later` or a docstring never counts. Falls back to dropping # comments line by line."""
    skip = {tokenize.COMMENT, tokenize.STRING}
    skip |= {getattr(tokenize, n) for n in ("FSTRING_MIDDLE",) if hasattr(tokenize, n)}
    try:
        spans = [(tok.start, tok.end) for tok in tokenize.generate_tokens(io.StringIO(src).readline)
                 if tok.type in skip]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return re.sub(r"#[^\n]*", " ", src)
    try:
        return _blank_spans(src, spans)
    except IndexError:
        return re.sub(r"#[^\n]*", " ", src)


def _calls_llm_api(src, filename):
    """A well-known LLM API is called in the code itself (not in a comment or a string)."""
    code = _python_code_only(src) if filename.endswith(".py") else _JS_STRINGS_COMMENTS.sub(" ", src)
    if _LLM_CALL.search(code):
        return True
    no_comments = (re.sub(r"#[^\n]*", " ", src) if filename.endswith(".py")
                   else re.sub(r"//[^\n]*|/\*.*?\*/", " ", src, flags=re.S))
    return bool(_LLM_SERVICE.search(no_comments))


def _names_llm(src, filename):
    if filename.endswith(".py"):
        names = _python_identifiers(src)
    else:
        names = re.findall(r"[A-Za-z_$][\w$]*", _JS_STRINGS_COMMENTS.sub(" ", src))
    return any(w in _LLM_WORDS for n in names for w in _words(n))


def _library_matches(module):
    module = module.strip()
    for lib in LLM_LIBRARIES:
        if module == lib or module.startswith(lib + ".") or module.startswith(lib + "/"):
            return True
    return False


def uses_llm(src, filename=".py"):
    """True if the file looks like LLM code (see LLM_LIBRARIES above)."""
    parts = Path(filename).parts[:-1]
    if any(_library_matches(part) for part in parts):
        return True
    if filename.endswith(".py"):
        for m in _PY_IMPORT.finditer(src):
            names = [m.group(1)] if m.group(1) else [n for n in re.split(r"\s*,\s*", m.group(2))]
            if any(_library_matches(n) for n in names if n):
                return True
    else:
        if any(_library_matches(m.group(1)) for m in _JS_IMPORT.finditer(src)):
            return True
    return _calls_llm_api(src, filename) or _names_llm(src, filename)


OWASP = {
    "LLM01": "Prompt injection", "LLM02": "Sensitive information disclosure",
    "LLM03": "Supply chain", "LLM05": "Improper output handling", "LLM06": "Excessive agency",
    "LLM07": "System prompt leakage", "LLM08": "Vector and embedding weaknesses",
    "LLM10": "Unbounded consumption",
}
FIX = {
    "LLM01": "Keep user text in its own user message, validate it, and never concatenate it into instructions.",
    "LLM02": "Send the model only the fields it needs; redact PII and never log or return secrets.",
    "LLM03": "Pin models to a revision/hash, avoid trust_remote_code and pickle, and pin dependencies.",
    "LLM05": "Treat model output as untrusted: no eval/exec/shell, parameterised SQL, escape HTML.",
    "LLM06": "Give agents read-only, narrowly scoped tools and require human approval for actions.",
    "LLM07": "Move credentials and internal rules out of the system prompt; load secrets from the environment in tools.",
    "LLM08": "Filter every vector query by tenant/user and restrict who can add documents.",
    "LLM10": "Set max tokens, timeouts, retry limits, input size limits and rate limits.",
}
# AST evidence shown with a finding, per category: feature -> explanation
EVIDENCE = {
    "LLM02": {
        "sensitive_field": "a query selects a sensitive column (password, token, card, ...)",
        "flow_data_to_prompt": "rows read from data reach a prompt sent to the model",
        "prompt_with_data_unguarded": "data can be sent to the model with no setting that prevents it",
        "default_share_true": "a default lets data be shared with the model",
        "rows_const_positive": "a constant sends sample rows to the model",
        "head_with_rows": "data-frame rows (head()) are included",
    },
    "LLM05": {
        "flow_model_to_exec": "model-written text reaches exec/eval/subprocess",
        "exec_unguarded": "code is executed on the host without a sandbox",
        "flow_model_to_sql": "model-written text reaches an SQL call",
        "sql_interpolated": "SQL is built with an f-string, + or format() instead of parameters",
    },
    "LLM06": {
        "db_connect_writable": "the database connection is writable",
        "sql_write_unguarded": "model-written SQL runs with no read-only mode or SELECT allowlist",
        "guard_denylist_only": "only a denylist of statements, which is easy to bypass",
        "sink_commit": "changes are committed",
    },
}


# ---------------------------------------------------------------- splitting code into units
def _assigned_names(code):
    return set(re.findall(r"^\s*([A-Za-z_]\w*)\s*(?::[^=]*)?=", code, re.M))


def python_units(src):
    """(start_line, end_line, kind, name, code_for_model, code_shown, context_lines) per unit.

    Functions and methods are scored with the module/class constants they use
    prepended, so a setting such as SAMPLE_ROWS = 5 is seen with the code that uses it.
    Assignments that no function uses are scored on their own.
    """
    units = function_units(src)
    if len(units) == 1 and units[0][2] == "module":  # syntax error: whole file
        s, e, kind, name, code = units[0]
        return [(s, e, kind, name, code, code, [])]
    consts = [u for u in units if u[2] in ("assign", "class_assign")]
    funcs = [u for u in units if u[2] in ("function", "method")]
    used = set()
    out = []
    for s, e, kind, name, code in funcs:
        ctx, ctx_lines = [], []
        for c in consts:
            if c[2] == "class_assign" and not name.startswith(c[3] + "."):
                continue
            if any(re.search(rf"\b{re.escape(n)}\b", code) for n in _assigned_names(c[4])):
                ctx.append(c[4])
                ctx_lines.append([c[0], c[1]])
                used.add(id(c))
        model_code = "\n\n".join(ctx + [code]) if ctx else code
        out.append((s, e, kind, name, model_code, code, ctx_lines))
    for c in consts:
        if id(c) not in used:
            out.append((c[0], c[1], c[2], c[3], c[4], c[4], []))
    return sorted(out, key=lambda u: u[0])


def ts_units(src):
    """Rough split of TypeScript/JavaScript into top-level declarations."""
    starts = [m.start() for m in re.finditer(r"^(export\s+|async\s+|const\s+|function\s+|let\s+|class\s+)", src, re.M)]
    if not starts:
        n = src.count("\n") + 1
        return [(1, n, "module", "<module>", src, src, [])]
    out = []
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(src)
        code = src[s:e].rstrip()
        first = src.count("\n", 0, s) + 1
        m = re.search(r"(?:function|const|let|class)\s+([A-Za-z_$][\w$]*)", code)
        out.append((first, first + code.count("\n"), "declaration", m.group(1) if m else "<anonymous>", code, code, []))
    return out


def code_files(target: Path):
    if target.is_file():
        return [target]
    return sorted(p for p in target.rglob("*")
                  if p.suffix in CODE_SUFFIXES and p.is_file() and not (set(p.parts) & SKIP_DIRS))


def _shown_path(model_path):
    """Model path for the report: relative to the repository when inside it, else the file name."""
    p = Path(model_path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.name


# ---------------------------------------------------------------- the scanner
class Scanner:
    """Loads the model once; scan_source / scan_path return JSON-serialisable dicts."""

    def __init__(self, model_path=DEFAULT_MODEL, min_confidence=0.0, all_files=False):
        loaded = joblib.load(model_path)
        if isinstance(loaded, dict):  # Lab 6 bundle
            self.model = loaded["model"]
            self.stage = loaded.get("stage")
            self.tau = float(loaded.get("tau", 0.0))
            self.version = loaded.get("version", "unknown")
        else:  # older bare pipelines (scanner_model.joblib, scanner_model_v2.joblib)
            self.model, self.stage, self.tau, self.version = loaded, None, 0.0, Path(model_path).stem
        self.model_path = _shown_path(model_path)
        self.min_confidence = float(min_confidence)
        self.all_files = bool(all_files)
        self.classes = list(self.model.classes_)

    def _confidences(self, codes):
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(codes)
        s = self.model.decision_function(codes)
        e = np.exp(s - s.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def _classify(self, codes, python):
        """Final label, confidence, how it was decided, and the model's own label per unit."""
        if not codes:
            return []
        decided = list(self.model.predict(codes))
        probs = self._confidences(codes)
        out = []
        for code, lab, p, is_py in zip(codes, decided, probs, python):
            final, how = lab, "model"
            if lab != "SAFE" and p[self.classes.index(lab)] < self.tau:
                final, how = "SAFE", "below_threshold"
            if self.stage and is_py:
                adjusted = adjust(final, code, self.stage)
                if adjusted != final:
                    how = "ast_veto" if adjusted == "SAFE" else "ast_confirmed"
                    final = adjusted
            conf = float(p[self.classes.index(final)]) if final in self.classes else 0.0
            out.append((final, conf, how, lab))
        return out

    def _finding(self, filename, unit, label, conf, how, model_label):
        start, end, kind, name, model_code, shown, ctx_lines = unit
        evidence = []
        if filename.endswith(".py"):
            f = features(model_code)
            evidence = [txt for key, txt in EVIDENCE.get(label, {}).items() if f.get(key)]
        return {
            "file": filename,
            "start_line": start,
            "end_line": end,
            "context_lines": ctx_lines,
            "unit": name,
            "unit_kind": kind,
            "category": label,
            "risk": OWASP.get(label, label),
            "confidence": round(conf, 3),
            "decided_by": how,
            "model_label": model_label,
            "evidence": evidence,
            "rules_agree": [r.name for r in rule_hits(shown) if r.category == label],
            "fix": FIX.get(label, ""),
            "snippet": shown.strip().splitlines()[0][:120] if shown.strip() else "",
        }

    def scan_source(self, code, filename="<string>.py"):
        """Scan one file's source text (e.g. the editor buffer). Returns the report dict."""
        if not (self.all_files or uses_llm(code, filename)):
            return self.report(filename, [], 0, 0, skipped=[filename])
        findings, n_units = self._scan_text(code, filename)
        return self.report(filename, findings, 1, n_units)

    def _scan_text(self, code, filename):
        units = python_units(code) if filename.endswith(".py") else ts_units(code)
        units = [u for u in units if u[4].strip()]
        results = self._classify([u[4] for u in units], [filename.endswith(".py")] * len(units))
        findings = [self._finding(filename, u, *r) for u, r in zip(units, results)
                    if r[0] != "SAFE" and r[1] >= self.min_confidence]
        return findings, len(units)

    def scan_path(self, target):
        """Scan a file or a folder. Returns the full report dict (schema: docs/scanner_api.md)."""
        target = Path(target).expanduser()
        if not target.exists():
            raise FileNotFoundError(f"path '{target}' does not exist")
        findings, errors, skipped, n_units, n_files = [], [], [], 0, 0
        for f in code_files(target):
            try:
                src = f.read_text(encoding="utf-8", errors="ignore")
                shown = str(f.relative_to(target)) if target.is_dir() else f.name
                if not (self.all_files or uses_llm(src, shown)):
                    skipped.append(shown)
                    continue
                n_files += 1
                found, n = self._scan_text(src, shown)
                findings += found
                n_units += n
            except Exception as exc:  # keep scanning the other files
                errors.append({"file": str(f), "error": f"{type(exc).__name__}: {exc}"})
        return self.report(str(target), findings, n_files, n_units, errors, skipped)

    def report(self, target, findings, n_files, n_units, errors=(), skipped=()):
        return {
            "schema_version": SCHEMA_VERSION,
            "tool": "llmscan",
            "model": {"version": self.version, "path": self.model_path, "second_stage": self.stage,
                      "threshold": self.tau, "min_confidence": self.min_confidence,
                      "all_files": self.all_files},
            "target": target,
            "summary": {"files_scanned": n_files, "files_skipped_no_llm": len(skipped),
                        "units_scanned": n_units, "findings": len(findings),
                        "by_category": {c: sum(f["category"] == c for f in findings)
                                        for c in OWASP if any(f["category"] == c for f in findings)}},
            "findings": findings,
            "scorecard": scorecard(findings),
            "skipped_files": list(skipped),
            "errors": list(errors),
        }


def scorecard(findings):
    return {cat: ("FAIL" if any(f["category"] == cat for f in findings) else "PASS") for cat in OWASP}


def scan(target, model_path=DEFAULT_MODEL, all_files=False):
    """Backwards-compatible helper: list of findings for a file or folder."""
    return Scanner(model_path, all_files=all_files).scan_path(target)["findings"]


def iter_units(target, all_files=True):
    """(file, start_line, code) for every unit the scanner scores in a file or folder.

    Kept for the pilot check scripts (experiments/pilot/check_*.py). By default every file
    is split, because the case files are excerpts whose library imports were cut.
    """
    for f in code_files(Path(target)):
        src = f.read_text(encoding="utf-8", errors="ignore")
        if not (all_files or uses_llm(src, f.name)):
            continue
        units = python_units(src) if f.suffix == ".py" else ts_units(src)
        for unit in units:
            yield f, unit[0], unit[4]


def to_markdown(report):
    out = ["# LLM security scan", "",
           f"Model `{report['model']['version']}`, {report['summary']['files_scanned']} files, "
           f"{report['summary']['units_scanned']} functions scanned, {report['summary']['findings']} findings "
           f"({report['summary']['files_skipped_no_llm']} files skipped: no LLM library used).", "",
           "| File:lines | OWASP | Confidence | Decided by | Evidence | Suggested fix |",
           "| --- | --- | --- | --- | --- | --- |"]
    for f in report["findings"]:
        ev = "; ".join(f["evidence"]) or "-"
        out.append(f"| `{f['file']}:{f['start_line']}-{f['end_line']}` ({f['unit']}) | {f['category']} {f['risk']} | "
                   f"{f['confidence']:.2f} | {f['decided_by']} | {ev} | {f['fix']} |")
    out += ["", "## Scorecard", "", "| Category | Status |", "| --- | --- |"]
    out += [f"| {c} {OWASP[c]} | {s} |" for c, s in report["scorecard"].items()]
    if report["errors"]:
        out += ["", "## Errors", ""] + [f"- `{e['file']}`: {e['error']}" for e in report["errors"]]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("target")
    ap.add_argument("--format", choices=["md", "json"], default="md")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--min-confidence", type=float, default=0.0,
                    help="hide findings whose calibrated confidence is below this value")
    ap.add_argument("--all-files", action="store_true",
                    help="also scan files that do not import or call an LLM library (skipped by default)")
    a = ap.parse_args(argv)
    target = Path(a.target).expanduser()
    if not target.exists():
        print(f"Error: path '{a.target}' does not exist", file=sys.stderr)
        return 2
    if not code_files(target):
        print(f"Warning: no Python/TypeScript/JavaScript files found in '{a.target}'", file=sys.stderr)
    report = Scanner(Path(a.model), a.min_confidence, a.all_files).scan_path(target)
    if a.format == "json":
        print(json.dumps(report, indent=2))
    else:
        print(to_markdown(report))
    return 1 if report["findings"] else 0


if __name__ == "__main__":
    sys.exit(main())
