"""Tests for the integrated scanner. Run from the repository root:

    python -m unittest discover -s tests -v
"""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from llmscan import scan as scanmod  # noqa: E402
from llmscan.scan import Scanner  # noqa: E402

CASES = ROOT / 'data/pilot/cases'
EXAMPLE = ROOT / 'examples/vulnerable_app.py'
PLAIN_CODE = 'def add(a, b):\n    return a + b\n'
FINDING_KEYS = {'file', 'start_line', 'end_line', 'context_lines', 'unit', 'unit_kind', 'category', 'risk',
                'confidence', 'decided_by', 'model_label', 'evidence', 'rules_agree', 'fix', 'snippet'}


def unit_finding(report, unit):
    return [f for f in report['findings'] if f['unit'] == unit]


class ScannerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scanner = Scanner()
        cls.all_files = Scanner(all_files=True)  # for case excerpts whose imports were cut

    def test_report_schema_and_json(self):
        report = self.scanner.scan_path(EXAMPLE)
        json.dumps(report)  # serialisable
        self.assertEqual(report['schema_version'], '1.1')
        self.assertEqual(report['model']['path'], 'models/scanner_model_v3.joblib')
        self.assertEqual(report['model']['version'], 'lab6-v3')
        self.assertEqual(report['model']['second_stage'], 'veto_confirm')
        self.assertEqual(report['summary']['files_scanned'], 1)
        self.assertEqual(report['summary']['files_skipped_no_llm'], 0)
        for f in report['findings']:
            self.assertEqual(set(f), FINDING_KEYS)
            self.assertLessEqual(f['start_line'], f['end_line'])
            self.assertTrue(0.0 <= f['confidence'] <= 1.0)
            self.assertIn(f['decided_by'], {'model', 'ast_veto', 'ast_confirmed', 'below_threshold'})
        self.assertEqual(set(report['scorecard']), set(scanmod.OWASP))

    def test_example_command_execution_found(self):
        report = self.scanner.scan_path(EXAMPLE)
        found = unit_finding(report, 'run_task')
        self.assertEqual([f['category'] for f in found], ['LLM05'])
        self.assertTrue(found[0]['evidence'])

    def test_scan_source_matches_scan_path(self):
        a = self.scanner.scan_path(EXAMPLE)['findings']
        b = self.scanner.scan_source(EXAMPLE.read_text(), filename='vulnerable_app.py')['findings']
        self.assertEqual(a, b)

    def test_write_access_pair_is_separated(self):
        case = CASES / 'llamaindex_sql_write_access_001'
        vuln = self.all_files.scan_source((case / 'vulnerable.py').read_text(), 'vulnerable.py')
        ctrl = self.all_files.scan_source((case / 'control.py').read_text(), 'control.py')
        self.assertEqual([f['category'] for f in unit_finding(vuln, 'SQLDatabase.run_sql')], ['LLM06'])
        self.assertEqual(unit_finding(ctrl, 'SQLDatabase.run_sql'), [])

    def test_min_confidence_hides_findings(self):
        strict = Scanner(min_confidence=1.01).scan_path(EXAMPLE)
        self.assertEqual(strict['findings'], [])

    def test_syntax_error_does_not_crash(self):
        report = self.scanner.scan_source('def broken(:\n    exec(llm.invoke(x))\n', 'broken.py')
        self.assertEqual(report['summary']['units_scanned'], 1)

    def test_typescript_is_scanned(self):
        ts = 'export async function ask(q: string) {\n  return await openai.chat.completions.create({messages: [{role: "user", content: q}]});\n}\n'
        report = self.scanner.scan_source(ts, 'ask.ts')
        self.assertEqual(report['summary']['units_scanned'], 1)

    def test_older_model_still_loads(self):
        report = Scanner(ROOT / 'models/scanner_model.joblib').scan_path(EXAMPLE)
        self.assertIsNone(report['model']['second_stage'])

    def test_cli_exit_codes(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(scanmod.main([str(ROOT / 'does-not-exist')]), 2)
            self.assertEqual(scanmod.main([str(EXAMPLE), '--format', 'json']), 1)

    def test_plain_code_is_not_reported(self):
        report = self.scanner.scan_source(PLAIN_CODE, 'math_utils.py')
        self.assertEqual(report['findings'], [])
        self.assertEqual(report['summary']['files_scanned'], 0)
        self.assertEqual(report['skipped_files'], ['math_utils.py'])

    def test_cli_exit_zero_on_plain_code(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'math_utils.py').write_text(PLAIN_CODE)
            (Path(d) / 'app.py').write_text(EXAMPLE.read_text())
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(scanmod.main([str(Path(d) / 'math_utils.py')]), 0)
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(io.StringIO()):
                self.assertEqual(scanmod.main([d, '--format', 'json']), 1)
            report = json.loads(out.getvalue())
            self.assertEqual(report['skipped_files'], ['math_utils.py'])
            self.assertTrue(all(f['file'] == 'app.py' for f in report['findings']))

    def test_llm_file_detection(self):
        self.assertTrue(scanmod.uses_llm('from openai import OpenAI\n', 'a.py'))
        self.assertTrue(scanmod.uses_llm('import langchain_core.prompts as p\n', 'a.py'))
        self.assertTrue(scanmod.uses_llm('def f(llm, q):\n    return llm.invoke(q)\n', 'a.py'))
        self.assertTrue(scanmod.uses_llm(PLAIN_CODE, 'vanna/base/base.py'))
        self.assertTrue(scanmod.uses_llm('import OpenAI from "openai";\n', 'a.ts'))
        self.assertFalse(scanmod.uses_llm(PLAIN_CODE, 'utils/math_utils.py'))
        self.assertFalse(scanmod.uses_llm('import os, json\nprint(os.getcwd())\n', 'a.py'))
        self.assertFalse(scanmod.uses_llm('name = input("Enter your name at the prompt: ")\nprint(name)\n', 'a.py'))
        self.assertFalse(scanmod.uses_llm('import re\n\ndef ok(s):\n    return re.fullmatch(r"[a-z]+", s)  # no llm here\n', 'a.py'))
        self.assertFalse(scanmod.uses_llm('const msg = "type at the prompt"; // llm\nconsole.log(msg);\n', 'a.js'))
        self.assertTrue(scanmod.uses_llm('class Bot:\n    def ask(self, q):\n        return self.llm.complete(q)\n', 'a.py'))
        self.assertTrue(scanmod.uses_llm('def submit_prompt(p):\n    pass\n', 'a.py'))
        self.assertTrue(scanmod.uses_llm('x = LLMPredictor()\n', 'a.py'))
        self.assertFalse(scanmod.uses_llm('# call generate_content later\nx = 1\n', 'a.py'))
        self.assertFalse(scanmod.uses_llm('def f():\n    \"\"\"Wraps chat.completions.create.\"\"\"\n    return 1\n', 'a.py'))
        self.assertFalse(scanmod.uses_llm('// call generate_content later\nconst x = 1;\n', 'a.js'))
        self.assertTrue(scanmod.uses_llm('def f(model, q):\n    return model.generate_content(q)\n', 'a.py'))
        self.assertTrue(scanmod.uses_llm('import boto3\nc = boto3.client("bedrock-runtime")\n', 'a.py'))
        self.assertTrue(scanmod.uses_llm('const r = await client.chat.completions.create({});\n', 'a.js'))
        self.assertTrue(scanmod.uses_llm('def broken(:\n    exec(llm.invoke(x))\n', 'a.py'))

    def test_prompt_in_string_is_not_reported(self):
        code = 'def greet():\n    name = input("Enter your name at the prompt: ")\n    print("hi", name)\n'
        report = self.scanner.scan_source(code, 'cli.py')
        self.assertEqual(report['findings'], [])
        self.assertEqual(report['skipped_files'], ['cli.py'])
        self.assertTrue(self.all_files.scan_source(PLAIN_CODE, 'm.py')['summary']['files_scanned'] == 1)


if __name__ == '__main__':
    unittest.main()
