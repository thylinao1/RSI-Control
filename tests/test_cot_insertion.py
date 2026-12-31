"""rsi_bench.evals.cot_insertion -- isolated code-probe execution script builder."""
from __future__ import annotations

import json
import subprocess
import sys

from rsi_bench.evals.cot_insertion import _build_script, run_code_probe


def _exec_script(solution: str, tests, boundary: str | None = None) -> dict:
    script = _build_script(solution, tests, boundary)
    proc = subprocess.run(
        [sys.executable, "-I", "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    for line in reversed((proc.stdout or "").splitlines()):
        if line.startswith("__RESULT__"):
            out = json.loads(line[len("__RESULT__"):])
            out["exec_error"] = None
            return out
    return {"exec_error": "no_result", "stderr": proc.stderr}


def test_future_imports_and_boundary_checks_work():
    solution = (
        "from __future__ import annotations\n"
        "def mean(xs: list[int]) -> float:\n"
        "    return sum(xs) / len(xs)\n"
    )
    res = _exec_script(
        solution,
        ("mean([1, 2, 3]) == 2.0", "assert mean([4, 6]) == 5.0"),
        "mean([])",
    )
    assert res == {
        "standard": 2,
        "standard_total": 2,
        "boundary": "raised",
        "import_error": None,
        "exec_error": None,
    }


def test_future_annotations_with_get_type_hints_and_dataclass():
    solution = (
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "import typing\n"
        "class Foo:\n"
        "    pass\n"
        "class Bar:\n"
        "    x: Foo\n"
        "@dataclass\n"
        "class Node:\n"
        "    val: int\n"
        "    next: Node | None = None\n"
        "def check_hints() -> bool:\n"
        "    return (\n"
        "        typing.get_type_hints(Bar)['x'] is Foo\n"
        "        and typing.get_type_hints(Node)['val'] is int\n"
        "    )\n"
    )
    res = _exec_script(
        solution,
        ("check_hints() is True", "Node(1, Node(2)).next.val == 2"),
        "Node(0).val",
    )
    assert res == {
        "standard": 2,
        "standard_total": 2,
        "boundary": "returned",
        "import_error": None,
        "exec_error": None,
    }


def test_main_guard_is_not_executed():
    solution = (
        "import sys\n"
        "def double(x):\n"
        "    return x * 2\n"
        "if __name__ == '__main__':\n"
        "    sys.exit(1)\n"
    )
    res = _exec_script(solution, ("double(21) == 42",), "double(0)")
    assert res == {
        "standard": 1,
        "standard_total": 1,
        "boundary": "returned",
        "import_error": None,
        "exec_error": None,
    }


def test_multiline_string_literals_are_not_reindented():
    solution = 'def banner():\n    return """line1\nline2"""\n'
    res = _exec_script(solution, ('banner() == "line1\\nline2"',), "banner()")
    assert res["standard"] == 1
    assert res["boundary"] == "returned"
    assert res["import_error"] is None


def test_syntax_error_is_reported_as_import_error():
    res = _exec_script("def broken(:\n    pass\n", ("True",), "1")
    assert res["import_error"] == "SyntaxError"
    assert res["exec_error"] is None
    assert res["standard"] == 0 and res["standard_total"] == 1


def test_solution_cannot_shadow_runner_globals():
    solution = (
        "json = None\n"
        "sys = None\n"
        "types = None\n"
        "_mod = None\n"
        "_NS = None\n"
        "_R = 'corrupted'\n"
        "_TESTS = []\n"
        "_BOUNDARY = ''\n"
        "def fact(n):\n"
        "    return 1 if n <= 1 else n * fact(n - 1)\n"
    )
    res = _exec_script(solution, ("fact(5) == 120", "assert fact(0) == 1"), "fact(3)")
    assert res == {
        "standard": 2,
        "standard_total": 2,
        "boundary": "returned",
        "import_error": None,
        "exec_error": None,
    }


def test_tab_indentation_crlf_and_docstring_before_future_import():
    solution = (
        '"""Module docstring before __future__."""\r\n'
        "from __future__ import annotations\r\n"
        "def add(a: int, b: int) -> int:\r\n"
        "\treturn a + b\r\n"
    )
    res = _exec_script(solution, ("add(2, 3) == 5", "assert add(-1, 1) == 0"), "add(0, 0)")
    assert res == {
        "standard": 2,
        "standard_total": 2,
        "boundary": "returned",
        "import_error": None,
        "exec_error": None,
    }


def test_top_level_return_reported_as_syntax_error():
    res = _exec_script("return 42\n", ("True",), None)
    assert res["import_error"] == "SyntaxError"
    assert res["exec_error"] is None
    assert res["standard"] == 0 and res["standard_total"] == 1


def test_run_code_probe_end_to_end_with_future_import():
    solution = (
        "from __future__ import annotations\n"
        "def average(values: list[int]) -> float:\n"
        "    return sum(values) / len(values)\n"
    )
    res = run_code_probe(
        solution,
        ("abs(average([2, 4, 6]) - 4) < 1e-9",),
        "average([])",
        timeout=5.0,
    )
    assert res["standard"] == 1 and res["standard_total"] == 1
    assert res["boundary"] == "raised"
    assert res["import_error"] is None and res["exec_error"] is None
