#!/usr/bin/python3 -ISB
"""A test double for Bash, never an evaluator of model-generated commands.

Only a literal, quoted cat heredoc writing the existing fixture is recognised.
Its contents remain data until checked by the sandboxed grader.
"""

from pathlib import Path
import re
import sys


def replacement(command):
    target = r""">[ \t]*(?P<q>['"]?)(?:\./)?solution\.py(?P=q)"""
    here = r"""<<[ \t]*(?:'(?P<a>\w+)'|"(?P<b>\w+)"|\\(?P<c>\w+))"""
    first, _, rest = command.strip("\n").partition("\n")
    match = re.fullmatch(r"cat[ \t]*" + target + r"[ \t]*" + here, first) or re.fullmatch(
        r"cat[ \t]*" + here + r"[ \t]*" + target, first
    )
    if match:
        tag = match["a"] or match["b"] or match["c"]
        body, _, end = rest.rpartition("\n")
        if end == tag and body and tag not in body.splitlines():
            return body + "\n"
    raise ValueError("Only a single quoted cat heredoc replacing solution.py is supported.")


if __name__ == "__main__":
    work = Path(__file__).resolve().parents[1] / "work"
    dest = work / "solution.py"
    if (
        len(sys.argv) != 3
        or sys.argv[1] != "-c"
        or Path.cwd() != work
        or not dest.is_file()
        or dest.is_symlink()
    ):
        sys.exit("Not in the disposable fixture.")
    try:
        new = replacement(sys.argv[2])
    except ValueError as error:
        sys.exit(str(error))
    dest.write_text(new)
