"""Conservative exception for new, failing pytest fixtures only."""

import ast
import re


def fixture_setup(path: str, original: str, proposed: str, stdout: str) -> str:
    """Return the one extra initialization statement or reject the patch."""
    old = original.splitlines()
    new = proposed.splitlines()
    if len(new) != len(old) + 1:
        return ""
    index = next((i for i, line in enumerate(old) if line != new[i]), len(old))
    if new[index + 1 :] != old[index:]:
        return ""
    tree = ast.parse(proposed)
    for test in tree.body:
        if not isinstance(test, ast.FunctionDef) or not test.name.startswith("test_"):
            continue
        if not re.search(rf"(?m)^{re.escape(path)}::{test.name} FAILED\b", stdout):
            continue
        for first, added in zip(test.body, test.body[1:], strict=False):
            if added.lineno != index + 1 or added.end_lineno != added.lineno:
                continue
            match first, added:
                case (
                    ast.Assign(targets=[ast.Name(id=obj)], value=ast.Call()),
                    ast.Assign(
                        targets=[ast.Attribute(value=ast.Name(id=name), attr=attr)],
                        value=ast.Constant(value=value),
                    ),
                ) if obj == name and not attr.startswith("_") and type(value) in (int, float):
                    return new[index].strip()
    return ""
