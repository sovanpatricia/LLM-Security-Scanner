"""Data-flow features from the Python AST (Lab 6, improvement A).

The step-4 model reads character n-grams, so it learns the topic of a function
(SQL, plotting, prompts) more than the path a value takes or the one guard that
makes the code safe. These features describe exactly that, for one function:

  sources  values written by the model (LLM call results, tool arguments such
           as `code` or `sql`) and values read from application data (rows
           from a database or a data frame)
  sinks    code execution (exec, eval, compile, subprocess, os.system), SQL
           execution, and calls that send a prompt to an LLM
  flows    a source reaches a sink through assignments in the same function
           (simple forward taint propagation, no inter-procedural analysis)
  guards   a sandbox, a raise on the path to the sink, read-only database
           access, a statement allowlist, defaults that keep data away from
           the model

The list of names is generic (OWASP LLM Top 10 patterns and common LLM
frameworks); it was not tuned on any test application. TypeScript or code
that does not parse gets an all-zero vector plus a `parse_failed` flag.
"""
import ast
import re
from functools import lru_cache

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin

LLM_CALLS = {'predict', 'apredict', 'complete', 'acomplete', 'chat', 'achat', 'invoke', 'ainvoke',
             'generate', 'create', 'submit_prompt', 'generate_content', 'run', 'stream', 'call_llm',
             'ask', 'query', 'chat_completion'}
LLM_RECEIVERS = re.compile(r'llm|model|client|chat|openai|anthropic|agent|completions|messages|chain|vn|genai', re.I)
MODEL_ARGS = re.compile(r'^(code|sql|query|command|cmd|script|expression|expr|statement|sql_query|plotly_code|'
                        r'python_code|shell|tool_input|action_input|llm_output|completion|generated\w*)$', re.I)
DATA_CALLS = {'fetchall', 'fetchone', 'fetchmany', 'read_sql', 'read_sql_query', 'run_sql', 'head', 'tail',
              'sample', 'to_csv', 'to_string', 'to_markdown', 'to_dict', 'to_json', 'find', 'find_one', 'get_rows'}
EXEC_CALLS = {'exec', 'eval', 'compile', 'system', 'popen', 'run', 'call', 'check_output', 'check_call',
              'Popen', 'execfile', 'runpy', 'run_path', 'run_module'}
EXEC_MODULES = {'subprocess', 'os', 'runpy', 'builtins'}
SQL_CALLS = {'execute', 'executemany', 'executescript', 'exec_driver_sql', 'run_sql', 'read_sql', 'raw'}
PROMPT_KW = re.compile(r'prompt|messages|content|context|sql_response|question|input', re.I)
SHARE_DEFAULT = re.compile(r'see_data|synthesize|include_rows|include_data|send_data|share|sample_rows|with_rows|'
                           r'show_rows|return_direct', re.I)
ROWS_CONST = re.compile(r'sample|rows|head|preview|n_rows|max_rows', re.I)
SANDBOX = re.compile(r'sandbox|docker|container|firejail|gvisor|e2b|jail|restricted|seccomp', re.I)
READONLY = re.compile(r'mode=ro|read_?only|query_only|readonly|immutable=1|SET TRANSACTION READ ONLY', re.I)
ALLOW_SELECT = re.compile(r'\^\\s\*SELECT|startswith\(\s*["\']select|\^SELECT|== *["\']select', re.I)
DENY_WORDS = re.compile(r'\\b(DROP|DELETE|TRUNCATE|ALTER)\\b|["\'](drop|delete|truncate)["\']', re.I)

NAMES = [
    'parse_failed', 'n_statements_log',
    'src_llm_call', 'src_model_arg', 'src_data',
    'sink_exec', 'sink_sql', 'sink_prompt', 'sink_commit',
    'flow_model_to_exec', 'flow_model_to_sql', 'flow_data_to_prompt', 'flow_model_to_prompt',
    'guard_sandbox', 'guard_raise', 'guard_raise_no_fallback', 'guard_readonly', 'guard_allow_select',
    'guard_denylist_only', 'default_share_true', 'default_share_false', 'rows_const_positive',
    'rows_const_zero', 'head_with_rows', 'head_zero', 'exec_unguarded', 'sql_write_unguarded',
    'prompt_with_data_unguarded', 'sql_interpolated', 'sql_parameterized', 'sql_select_star',
    'sensitive_field', 'db_connect', 'db_connect_writable',
]
SENSITIVE = re.compile(r'password|passwd|secret|token|api_?key|ssn|credit_?card|card_?number|\bcard\b|iban|salary|'
                       r'private_?key|credential', re.I)
CONNECT_CALLS = {'connect', 'create_engine', 'from_uri', 'create_async_engine'}


def _call_name(node):
    f = node.func
    if isinstance(f, ast.Name):
        return f.id, ''
    if isinstance(f, ast.Attribute):
        recv = f.value
        recv_name = ''
        while isinstance(recv, ast.Attribute):
            recv_name = recv.attr + '.' + recv_name
            recv = recv.value
        if isinstance(recv, ast.Name):
            recv_name = recv.id + '.' + recv_name
        elif isinstance(recv, ast.Call):
            recv_name = _call_name(recv)[0] + '.' + recv_name
        return f.attr, recv_name
    return '', ''


def _names_in(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | \
           {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}


def _targets(node):
    out = set()
    for t in getattr(node, 'targets', [getattr(node, 'target', None)]):
        if t is None:
            continue
        for n in ast.walk(t):
            if isinstance(n, ast.Name):
                out.add(n.id)
            elif isinstance(n, ast.Attribute):
                out.add(n.attr)
    return out


def _is_llm_call(name, recv):
    return name in LLM_CALLS and bool(LLM_RECEIVERS.search(recv or name))


def _is_exec(name, recv):
    if name in ('exec', 'eval', 'compile', 'execfile'):
        return recv == ''
    return name in EXEC_CALLS and recv.split('.')[0] in EXEC_MODULES


def _is_sql(name, recv):
    return name in SQL_CALLS and not _is_exec(name, recv)


def _const_int(node):
    return isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool)


def analyse(code):
    """Return a dict of feature values for one unit of Python code."""
    f = dict.fromkeys(NAMES, 0.0)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        f['parse_failed'] = 1.0
        return f
    f['n_statements_log'] = float(np.log1p(sum(isinstance(n, ast.stmt) for n in ast.walk(tree))))
    text = code

    model_vars, data_vars = set(), set()
    # parameters and defaults
    for fn in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
        args = fn.args.args + fn.args.kwonlyargs
        for a in args:
            if MODEL_ARGS.match(a.arg):
                model_vars.add(a.arg)
                f['src_model_arg'] = 1.0
        defaults = list(zip(fn.args.args[len(fn.args.args) - len(fn.args.defaults):], fn.args.defaults)) + \
            [(a, d) for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults) if d is not None]
        for a, d in defaults:
            if SHARE_DEFAULT.search(a.arg) and isinstance(d, ast.Constant):
                if d.value is True or (_const_int(d) and d.value > 0):
                    f['default_share_true'] = 1.0
                elif d.value is False or d.value == 0:
                    f['default_share_false'] = 1.0

    # constants such as SAMPLE_ROWS = 5
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and getattr(node, 'value', None) is not None:
            names = _targets(node)
            if any(ROWS_CONST.search(n) for n in names) and _const_int(node.value):
                f['rows_const_positive' if node.value.value > 0 else 'rows_const_zero'] = 1.0
            if any(SHARE_DEFAULT.search(n) for n in names) and isinstance(node.value, ast.Constant):
                if node.value.value is True:
                    f['default_share_true'] = 1.0
                elif node.value.value is False:
                    f['default_share_false'] = 1.0

    # forward taint propagation over assignments, in source order, two passes for loops
    stmts = sorted((n for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign,
                                                                 ast.With, ast.For))),
                   key=lambda n: (n.lineno, n.col_offset))
    for _ in range(2):
        for node in stmts:
            if isinstance(node, ast.With):
                for item in node.items:
                    if item.optional_vars is not None:
                        used = _names_in(item.context_expr)
                        tgt = {n.id for n in ast.walk(item.optional_vars) if isinstance(n, ast.Name)}
                        if used & data_vars:
                            data_vars |= tgt
                continue
            value = node.iter if isinstance(node, ast.For) else getattr(node, 'value', None)
            if value is None:
                continue
            tgt = _targets(node)
            used = _names_in(value)
            calls = [_call_name(c) for c in ast.walk(value) if isinstance(c, ast.Call)]
            if any(_is_llm_call(n, r) for n, r in calls) or used & model_vars:
                model_vars |= tgt
            if any(n in DATA_CALLS for n, _ in calls) or used & data_vars:
                data_vars |= tgt
    if model_vars - {a for a in model_vars if MODEL_ARGS.match(a)}:
        f['src_llm_call'] = 1.0
    if data_vars or any(isinstance(c, ast.Call) and _call_name(c)[0] in DATA_CALLS for c in ast.walk(tree)):
        f['src_data'] = 1.0

    # sinks and flows
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        name, recv = _call_name(call)
        arg_names = set()
        for a in list(call.args) + [k.value for k in call.keywords]:
            arg_names |= _names_in(a)
        direct_llm = any(isinstance(c, ast.Call) and _is_llm_call(*_call_name(c))
                         for a in call.args for c in ast.walk(a))
        if _is_exec(name, recv) or (name == 'run' and 'executable' in ast.unparse(call)):
            f['sink_exec'] = 1.0
            if arg_names & model_vars or direct_llm:
                f['flow_model_to_exec'] = 1.0
        elif _is_sql(name, recv):
            f['sink_sql'] = 1.0
            if arg_names & model_vars or direct_llm:
                f['flow_model_to_sql'] = 1.0
            if call.args:
                first = call.args[0]
                if isinstance(first, (ast.JoinedStr, ast.BinOp)) or (
                        isinstance(first, ast.Call) and _call_name(first)[0] == 'format'):
                    f['sql_interpolated'] = 1.0
                if isinstance(first, ast.Call) and _call_name(first)[0] == 'text' and first.args and \
                        isinstance(first.args[0], (ast.JoinedStr, ast.BinOp)):
                    f['sql_interpolated'] = 1.0
                if len(call.args) > 1:
                    f['sql_parameterized'] = 1.0
                sql_text = ast.unparse(first)
                if re.search(r'select\s+\*', sql_text, re.I):
                    f['sql_select_star'] = 1.0
                if re.search(r'select\b', sql_text, re.I) and SENSITIVE.search(sql_text):
                    f['sensitive_field'] = 1.0
        if name in CONNECT_CALLS:
            f['db_connect'] = 1.0
        if _is_llm_call(name, recv) or name in ('format_messages', 'format_prompt'):
            f['sink_prompt'] = 1.0
            kw_names = set()
            for k in call.keywords:
                if k.arg and PROMPT_KW.search(k.arg):
                    kw_names |= _names_in(k.value)
            for a in call.args:
                kw_names |= _names_in(a)
            if kw_names & data_vars:
                f['flow_data_to_prompt'] = 1.0
            if kw_names & (model_vars - {a for a in model_vars if MODEL_ARGS.match(a)}):
                f['flow_model_to_prompt'] = 1.0
        if name in ('commit', 'begin'):
            f['sink_commit'] = 1.0
        if name == 'head':
            if not call.args or (_const_int(call.args[0]) and call.args[0].value > 0):
                f['head_with_rows'] = 1.0
            elif _const_int(call.args[0]) and call.args[0].value == 0:
                f['head_zero'] = 1.0
    # f-strings that put data into prompt-like strings
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr) and _names_in(node) & data_vars:
            parent_text = ast.unparse(node)
            if PROMPT_KW.search(parent_text) or 'dataframe' in parent_text.lower():
                f['flow_data_to_prompt'] = 1.0

    # guards
    f['guard_sandbox'] = float(bool(SANDBOX.search(text)))
    raises = [n for n in ast.walk(tree) if isinstance(n, ast.Raise)]
    f['guard_raise'] = float(bool(raises))
    f['guard_readonly'] = float(bool(READONLY.search(text)))
    f['guard_allow_select'] = float(bool(ALLOW_SELECT.search(text)))
    f['guard_denylist_only'] = float(bool(DENY_WORDS.search(text)) and not f['guard_allow_select'])
    # raise inside an `if` and no unguarded exec/sql fallback at the same level
    for fn in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
        body = fn.body
        tail_has_sink = False
        for st in body:
            if isinstance(st, (ast.Return, ast.Expr, ast.Assign)) and any(
                    isinstance(c, ast.Call) and (_is_exec(*_call_name(c)) or (_call_name(c)[0] == 'run' and
                                                 'executable' in ast.unparse(c)))
                    for c in ast.walk(st)):
                tail_has_sink = True
        if any(isinstance(st, ast.Raise) for st in body) or (
                raises and not tail_has_sink and f['sink_exec']):
            f['guard_raise_no_fallback'] = 1.0

    f['db_connect_writable'] = float(bool(f['db_connect']) and not f['guard_readonly'])
    guarded_exec = f['guard_sandbox'] and (f['guard_raise_no_fallback'] or not f['sink_exec'])
    f['exec_unguarded'] = float(bool(f['flow_model_to_exec'] or (f['sink_exec'] and f['src_model_arg']))
                                and not guarded_exec)
    f['sql_write_unguarded'] = float(bool(f['sink_sql'] and (f['flow_model_to_sql'] or f['src_model_arg']))
                                     and not (f['guard_readonly'] or f['guard_allow_select']))
    f['prompt_with_data_unguarded'] = float(bool(f['flow_data_to_prompt'] or f['default_share_true'] or
                                                 f['rows_const_positive'] or f['head_with_rows'])
                                            and not (f['default_share_false'] or f['rows_const_zero'] or f['head_zero']))
    return f


@lru_cache(maxsize=None)
def _cached(code):
    return analyse(code)


def features(code):
    """Cached feature dict (do not modify the returned dict)."""
    return _cached(code)


# Features that describe a risk or a protection, not only the topic of the code
# (no plain "there is SQL here" or size features).
RISK_NAMES = [n for n in NAMES if n.startswith(('flow_', 'guard_')) or n in {
    'exec_unguarded', 'sql_write_unguarded', 'prompt_with_data_unguarded', 'sql_interpolated',
    'sql_parameterized', 'sensitive_field', 'db_connect_writable', 'default_share_true', 'default_share_false',
    'rows_const_positive', 'rows_const_zero', 'head_with_rows', 'head_zero'}]


class FlowFeatures(BaseEstimator, TransformerMixin):
    """Sparse matrix of the AST data-flow features, one row per code string.

    subset='all' uses every feature, subset='risk' only RISK_NAMES.
    """

    def __init__(self, subset='all'):
        self.subset = subset

    def _names(self):
        return NAMES if self.subset == 'all' else RISK_NAMES

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        names = self._names()
        rows = [[features(c)[n] for n in names] for c in X]
        return sparse.csr_matrix(np.array(rows, dtype=float))

    def get_feature_names_out(self, input_features=None):
        return np.array([f'flow:{n}' for n in self._names()])


# ---------------------------------------------------------------- symbolic second stage
def protected_against(label, f):
    """True when the AST shows the protection that removes this category's risk."""
    if label == 'LLM06':
        return bool(f['guard_readonly'] or f['guard_allow_select'])
    if label == 'LLM05':
        exec_guarded = f['sink_exec'] and f['guard_sandbox'] and f['guard_raise_no_fallback']
        sql_guarded = f['sink_sql'] and f['sql_parameterized'] and not f['sql_interpolated'] and not f['sink_exec']
        return bool(exec_guarded or sql_guarded)
    if label == 'LLM02':
        return bool((f['default_share_false'] or f['rows_const_zero'] or f['head_zero'])
                    and not f['sensitive_field'])
    return False


def risk_evidence(f):
    """Categories with clear, unguarded risk evidence in the AST."""
    found = []
    if f['exec_unguarded'] or (f['sink_sql'] and f['sql_interpolated'] and not f['sql_parameterized']):
        found.append('LLM05')
    if f['db_connect_writable'] or f['sql_write_unguarded']:
        found.append('LLM06')
    if f['sensitive_field'] or f['prompt_with_data_unguarded']:
        found.append('LLM02')
    return found


def adjust(label, code, mode='veto'):
    """Second stage on one unit's model prediction.

    veto:          a non-SAFE prediction becomes SAFE when the matching protection is present
    veto_confirm:  also, a SAFE prediction becomes category X when X is the only
                   category with unguarded risk evidence
    """
    f = features(code)
    if f['parse_failed']:
        return label
    if label != 'SAFE' and protected_against(label, f):
        return 'SAFE'
    if mode == 'veto_confirm' and label == 'SAFE':
        found = risk_evidence(f)
        if len(found) == 1 and not protected_against(found[0], f):
            return found[0]
    return label
