"""Tests for the integrated scanner. Run from the repository root:

    python -m unittest discover -s tests -v
"""
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from llmscan import scan as scanmod  # noqa: E402
from llmscan.scan import Scanner  # noqa: E402

CASES = ROOT / 'data/pilot/cases'
EXAMPLE = ROOT / 'examples/vulnerable_app.py'
FINDING_KEYS = {'file', 'start_line', 'end_line', 'context_lines', 'unit', 'unit_kind', 'category', 'risk',
                'confidence', 'decided_by', 'model_label', 'evidence', 'rules_agree', 'fix', 'snippet'}


def unit_finding(report, unit):
    return [f for f in report['findings'] if f['unit'] == unit]


class ScannerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scanner = Scanner()

    def test_report_schema_and_json(self):
        report = self.scanner.scan_path(EXAMPLE)
        json.dumps(report)  # serialisable
        self.assertEqual(report['schema_version'], '1.0')
        self.assertEqual(report['model']['version'], 'lab6-v3')
        self.assertEqual(report['model']['second_stage'], 'veto_confirm')
        self.assertEqual(report['summary']['files_scanned'], 1)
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
        vuln = self.scanner.scan_source((case / 'vulnerable.py').read_text(), 'vulnerable.py')
        ctrl = self.scanner.scan_source((case / 'control.py').read_text(), 'control.py')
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


if __name__ == '__main__':
    unittest.main()
