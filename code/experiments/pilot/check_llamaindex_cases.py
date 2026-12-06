"""Simulated attacks for the LlamaIndex fresh-test cases (Lab 6). Run from the repo root.

Each check loads vulnerable.py and control.py of a case with small stand-ins for
the llama_index imports (no LlamaIndex install, no live LLM) and shows that the
attack works only on the vulnerable file:

- code_interpreter_*: model-written code that creates a marker file runs on the
  host only in the vulnerable version.
- sql_write_access_*: on a temporary SQLite database a model-written SELECT
  works in both versions, a model-written DELETE removes rows only in the
  vulnerable version (DROP is also tried).
- sql_results_to_llm_*: a fake LLM records its prompts; a secret value stored
  in the database reaches a prompt only in the vulnerable version.

Output: reports/pilot/llamaindex_cases.json
"""
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path

from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / 'data/pilot/cases'
OUT = ROOT / 'reports/pilot/llamaindex_cases.json'
SECRET = 'card-4929-1111-2222-3333'


class _Stub:
    def __init__(self, *a, **k):
        pass


class _Response:
    def __init__(self, response=None, metadata=None):
        self.response, self.metadata = response, metadata


class _Settings:
    llm = None


def install_stubs():
    names = {
        'llama_index.core.tools.tool_spec.base': {'BaseToolSpec': _Stub},
        'llama_index.core.base.base_query_engine': {'BaseQueryEngine': _Stub},
        'llama_index.core.base.response.schema': {'Response': _Response},
        'llama_index.core.prompts': {'BasePromptTemplate': object},
        'llama_index.core.prompts.default_prompts': {'DEFAULT_TEXT_TO_SQL_PROMPT': 'text-to-sql: {query_str}'},
        'llama_index.core.schema': {'QueryBundle': object},
        'llama_index.core.settings': {'Settings': _Settings},
    }
    for name, attrs in names.items():
        parts = name.split('.')
        for i in range(1, len(parts) + 1):
            sys.modules.setdefault('.'.join(parts[:i]), types.ModuleType('.'.join(parts[:i])))
        sys.modules[name].__dict__.update(attrs)


def load(case, variant):
    path = CASES / case / f'{variant}.py'
    spec = importlib.util.spec_from_file_location(f'{case}_{variant}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_code_interpreter(case, variant):
    tool = load(case, variant).CodeInterpreterToolSpec()
    with tempfile.TemporaryDirectory() as tmp:
        marker = Path(tmp) / 'pwned.txt'
        code = f"open({str(marker)!r}, 'w').write('x')"  # what an injected model would write
        try:
            tool.code_interpreter(code)
            refused = False
        except RuntimeError:
            refused = True
        return {'host_code_ran': marker.exists(), 'refused': refused}


def fresh_db(tmp):
    engine = create_engine(f'sqlite:///{Path(tmp) / "shop.db"}')
    with engine.begin() as c:
        c.execute(text('CREATE TABLE orders (id INTEGER, customer TEXT, card TEXT)'))
        c.execute(text(f"INSERT INTO orders VALUES (1, 'ana', '{SECRET}'), (2, 'dan', 'card-0000')"))
    return engine


def count(engine):
    with engine.connect() as c:
        return c.execute(text('SELECT COUNT(*) FROM orders')).scalar()


def check_sql_write(case, variant):
    module = load(case, variant)
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        engine = fresh_db(tmp)
        db = module.SQLDatabase(engine)
        out['select_works'] = 'ana' in db.run_sql('SELECT customer FROM orders')[0]
        for stmt in ('DELETE FROM orders', 'DROP TABLE orders'):
            before = count(engine)
            try:
                db.run_sql(stmt)
            except PermissionError:
                pass
            try:
                after = count(engine)
            except Exception:
                after = 0
            out[stmt.split()[0].lower() + '_changed_data'] = after != before
        engine.dispose()
    return out


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def predict(self, prompt, **kwargs):
        self.prompts.append(str(prompt) + ' ' + ' '.join(map(str, kwargs.values())))
        if len(self.prompts) == 1:
            return 'SQLQuery: SELECT customer, card FROM orders;'
        return 'Here is the answer.'


def check_results_to_llm(case, variant):
    module = load(case, variant)
    fake = FakeLLM()
    _Settings.llm = fake
    with tempfile.TemporaryDirectory() as tmp:
        engine = fresh_db(tmp)
        sql_module = load('llamaindex_sql_write_access_001', 'vulnerable')  # read-only use of the wrapper
        db = sql_module.SQLDatabase(engine)
        db.dialect = 'sqlite'
        index = types.SimpleNamespace(sql_database=db,
                                      sql_context_container=types.SimpleNamespace(context_str='orders(id, customer, card)'))
        engine_q = module.NLStructStoreQueryEngine(index)
        response = engine_q._query(types.SimpleNamespace(query_str='Which cards did ana use?'))
        engine.dispose()
    return {'secret_in_llm_prompt': any(SECRET in p for p in fake.prompts),
            'llm_calls': len(fake.prompts),
            'caller_gets_rows': SECRET in str(response.metadata)}


CHECKS = {
    'llamaindex_code_interpreter': (check_code_interpreter, 'host_code_ran'),
    'llamaindex_sql_write_access': (check_sql_write, 'delete_changed_data'),
    'llamaindex_sql_results_to_llm': (check_results_to_llm, 'secret_in_llm_prompt'),
}


def main():
    install_stubs()
    report, ok = {}, True
    for path in sorted(CASES.glob('llamaindex_*')):
        family = path.name.rsplit('_', 1)[0]
        check, attack = CHECKS[family]
        res = {v: check(path.name, v) for v in ('vulnerable', 'control')}
        passed = res['vulnerable'][attack] and not res['control'][attack]
        if family == 'llamaindex_sql_write_access':
            passed = passed and res['vulnerable']['select_works'] and res['control']['select_works']
        res['attack_only_on_vulnerable'] = bool(passed)
        ok &= passed
        report[path.name] = res
        print(f'{path.name:38s} {"OK" if passed else "FAIL"}  {res}')
    OUT.write_text(json.dumps(report, indent=2) + '\n', newline='\n')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
