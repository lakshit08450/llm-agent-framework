"""
tools/calculator.py

A safe arithmetic calculator tool. Deliberately avoids raw eval() — parses
the expression into an AST and only allows numeric operators, so a
malicious or malformed LLM-generated expression can't execute arbitrary
Python.
"""

from __future__ import annotations

import ast
import operator
from typing import Any, Dict

from tools.base_tool import ToolDefinition

_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant: {node.value!r}")

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError(f"Operator not allowed: {op_type.__name__}")
        return _ALLOWED_OPERATORS[op_type](
            _safe_eval(node.left), _safe_eval(node.right)
        )

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError(f"Operator not allowed: {op_type.__name__}")
        return _ALLOWED_OPERATORS[op_type](_safe_eval(node.operand))

    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def _calculate(expression: str) -> Dict[str, Any]:
    """
    Evaluate a basic arithmetic expression, e.g. "15% of 340" should be
    phrased by the LLM as "(15/100)*340" — we only accept numeric syntax,
    not natural language.
    """
    try:
        parsed = ast.parse(expression, mode="eval")
        result = _safe_eval(parsed.body)
        return {"expression": expression, "result": result}
    except Exception as e:
        return {"expression": expression, "error": f"Could not evaluate: {e}"}


calculator_tool = ToolDefinition(
    name="calculator",
    description=(
        "Evaluates a basic arithmetic expression using +, -, *, /, %, ** "
        "and parentheses. Input must be valid numeric Python-style syntax "
        "(e.g. '(15/100)*340'), not natural language."
    ),
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "A numeric arithmetic expression to evaluate.",
            }
        },
        "required": ["expression"],
    },
    run=_calculate,
)
