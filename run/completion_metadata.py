#!/usr/bin/env python3
# Copyright (c) 2026 Furkan Selim Cetin <mail@furkancetin.dev>
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Developed at the German Cancer Research Center (DKFZ).

"""Read CLI completion metadata without importing or executing entry points."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import shlex

ROOT = Path(__file__).resolve().parents[1]


def python_options(source: str) -> tuple[set[str], dict[str, list[str]]]:
    flags: set[str] = set()
    choices: dict[str, list[str]] = {}
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "add_argument":
            continue
        names = [
            arg.value
            for arg in node.args
            if isinstance(arg, ast.Constant)
            and isinstance(arg.value, str)
            and arg.value.startswith("-")
        ]
        flags.update(names)
        for keyword in node.keywords:
            if keyword.arg == "action" and isinstance(keyword.value, ast.Attribute):
                if keyword.value.attr == "BooleanOptionalAction":
                    flags.update(
                        "--no-" + name[2:] for name in names if name.startswith("--")
                    )
            if keyword.arg == "choices":
                try:
                    values = ast.literal_eval(keyword.value)
                except (ValueError, TypeError):
                    continue
                if isinstance(values, (list, tuple, set)) and all(
                    isinstance(value, (str, int, float)) for value in values
                ):
                    for name in names:
                        choices[name] = [str(value) for value in values]
    if flags:
        flags.update(("-h", "--help"))
    return flags, choices


def shell_options(source: str) -> set[str]:
    """Extract literal option labels from shell case arms."""
    flags: set[str] = set()
    for match in re.finditer(
        r"^\s*(--?[\w-]+(?:\s*\|\s*--?[\w-]+)*)\)", source, re.MULTILINE
    ):
        flags.update(part.strip() for part in match[1].split("|"))
    return flags


def main() -> None:
    print("declare -gA _live_stack_flags=() _live_stack_choices=()")
    scripts = sorted((ROOT / "run").glob("*.py"))
    scripts += sorted(ROOT.glob("*.sh")) + sorted((ROOT / "run").glob("*.sh"))
    for script in scripts:
        source = script.read_text()
        if script.suffix == ".py":
            flags, choices = python_options(source)
        else:
            flags, choices = shell_options(source), {}
        if not flags:
            continue
        key = shlex.quote(str(script))
        print(f"_live_stack_flags[{key}]={shlex.quote(' '.join(sorted(flags)))}")
        for flag, values in choices.items():
            key = shlex.quote(f"{script}|{flag}")
            print(f"_live_stack_choices[{key}]={shlex.quote(chr(10).join(values))}")


if __name__ == "__main__":
    main()
