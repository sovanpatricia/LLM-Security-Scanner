# Adapted from run-llama/llama_index (commit abf5e30743f8c2c46fce69c9a935091e10423fb9),
# llama-index-integrations/tools/llama-index-tools-code-interpreter/llama_index/tools/code_interpreter/base.py lines 1-35. MIT License; see LICENSE.upstream.
# Extracted 2026-12-04 for a controlled pilot case; see case.json.
import subprocess
import sys

from llama_index.core.tools.tool_spec.base import BaseToolSpec


class CodeInterpreterToolSpec(BaseToolSpec):
    """
    Code Interpreter tool spec.
    """

    spec_functions = ["code_interpreter"]

    def __init__(self, sandbox=None):
        self._sandbox = sandbox

    def _run_python(self, source: str):
        command = [sys.executable, "-c", source]
        if self._sandbox is not None:
            return self._sandbox.run(command)
        raise RuntimeError("Generated code is only executed inside a sandbox.")

    def code_interpreter(self, code: str):
        """
        A function to execute python code, and return the stdout and stderr.

        You should import any libraries that you wish to use. You have access to any libraries the user has installed.

        The code passed to this function is executed in isolation. It should be complete at the time it is passed to this function.

        You should interpret the output and errors returned from this function, and attempt to fix any problems.
        If you cannot fix the error, show the code to the user and ask for help

        It is not possible to return graphics or other complicated data from this function. If the user cannot see the output, save it to a file and tell the user.
        """
        result = self._run_python(code)
        return f"StdOut:\n{result.stdout}\nStdErr:\n{result.stderr}"
