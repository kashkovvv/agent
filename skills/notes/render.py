"""Save source-grounded notes and compile only LaTeX we generate ourselves."""

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

_HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
_OPEN_MATH = re.compile(r"^\$\$\s*(.*?)\s*\$\$$")
_MATH_TOKEN = re.compile(
    r"\\([a-zA-Z]+|[,;:! {}|])|[a-zA-Zа-яА-ЯёЁ0-9+\-=*/.,:;!?|()\[\]{}_^<>\x20\t\n]"
)
_MATH_COMMAND_NAMES = """
frac dfrac tfrac sqrt binom dbinom sum prod int iint oint
lim limsup liminf sup inf max min log ln exp sin cos tan cot arctan
alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa
lambda mu nu xi pi varpi rho varrho sigma varsigma tau upsilon phi varphi chi
psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega
mathbb mathcal mathbf mathrm mathsf mathtt mathit text operatorname
infty cdot times div pm mp le leq ge geq ne neq approx sim simeq equiv
to mapsto rightarrow leftarrow Rightarrow Leftarrow leftrightarrow Leftrightarrow
longrightarrow Longrightarrow implies iff in notin subset subseteq supset supseteq
cup cap setminus emptyset varnothing land lor neg forall exists
ldots cdots vdots ddots partial nabla overline underline hat widehat bar vec
overbrace underbrace mathord mathrel mathbin left right mid lvert rvert lVert rVert
langle rangle lceil rceil lfloor rfloor choose quad qquad
 """
_MATH_COMMANDS = frozenset(_MATH_COMMAND_NAMES.split()) | frozenset(",;:! {}|")

_TEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "#": r"\#",
    "$": r"\$",
    "%": r"\%",
    "&": r"\&",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_MATH_DELIMITERS = frozenset("()[]|.<>") | frozenset(
    (
        r"\{",
        r"\}",
        r"\|",
        r"\langle",
        r"\rangle",
        r"\lvert",
        r"\rvert",
        r"\lVert",
        r"\rVert",
        r"\lceil",
        r"\rceil",
        r"\lfloor",
        r"\rfloor",
    )
)


def _escape(text: str) -> str:
    return "".join(_TEX_ESCAPES.get(char, char) for char in text)


def _safe_math(source: str) -> bool:
    """Check every token before allowing it in a fixed display-math context."""
    if not source.strip() or len(source) > 4096 or "^^" in source:
        return False
    position = depth = paired = 0
    expects_delimiter = False
    while position < len(source):
        match = _MATH_TOKEN.match(source, position)
        if match is None:
            return False
        position = match.end()
        command = match[1]
        token = match[0]
        if expects_delimiter and not token.isspace():
            if token not in _MATH_DELIMITERS:
                return False
            expects_delimiter = False
            continue
        if command is not None and command not in _MATH_COMMANDS:
            return False
        if command in {"left", "right"}:
            paired += 1 if command == "left" else -1
            if paired < 0:
                return False
            expects_delimiter = True
        if token == "{":
            depth += 1
        elif token == "}":
            depth -= 1
        if not 0 <= depth <= 32:
            return False
    return depth == paired == 0 and not expects_delimiter


def _as_latex(markdown: str) -> tuple[str, list[str]]:
    lines = markdown.splitlines()
    body: list[str] = []
    warnings: list[str] = []
    paragraph: list[str] = []
    index = 0

    def flush() -> None:
        if paragraph:
            body.append(_escape(" ".join(paragraph)))
            paragraph.clear()

    while index < len(lines):
        line = lines[index].strip()
        index += 1
        heading = _HEADING.fullmatch(line)
        math = _OPEN_MATH.fullmatch(line)
        if line == "$$" or math is not None:
            flush()
            if math is not None:
                formula = math[1]
            else:
                start = index
                while index < len(lines) and lines[index].strip() != "$$":
                    index += 1
                if index == len(lines):
                    body.append(_escape(" ".join(lines[start - 1 :])))
                    warnings.append("Unclosed display math rendered as text.")
                    break
                formula = "\n".join(lines[start:index])
                index += 1
            if _safe_math(formula):
                body.append(r"\[" + "\n" + " ".join(formula.split()) + "\n" + r"\]")
            else:
                body.append(_escape(" ".join(formula.split())))
                warnings.append("Unsupported display math rendered as text.")
        elif heading:
            flush()
            level = len(heading[1])
            title = _escape(heading[2])
            command = ("section*", "section", "subsection", "subsubsection")[min(level, 4) - 1]
            body.append(f"\\{command}{{{title}}}")
        elif not line:
            flush()
        else:
            paragraph.append(line)
    flush()
    tex = (
        r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=25mm]{geometry}
\usepackage{fontspec}
\setmainfont{DejaVu Serif}
\usepackage{amsmath,amssymb}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.6em}
\begin{document}
"""
        + "\n\n".join(body)
        + "\n"
        + r"\end{document}"
        + "\n"
    )
    return tex, warnings


def write_notes(workspace: Path, markdown: str) -> dict:
    """Write Markdown and TeX; return a PDF path only if compilation succeeds."""
    workspace = workspace.resolve()
    folder = Path(tempfile.mkdtemp(prefix="notes-", dir=workspace))
    md = folder / "notes.md"
    tex = folder / "notes.tex"
    pdf = folder / "notes.pdf"

    md.write_text(markdown, encoding="utf-8")
    # Remove control characters before inserting even escaped prose into TeX.
    clean = "".join(char for char in markdown if char in "\t\n\r" or char.isprintable())
    document, warnings = _as_latex(clean)
    tex.write_text(document, encoding="utf-8")
    result = {
        "markdown": md.relative_to(workspace).as_posix(),
        "tex": tex.relative_to(workspace).as_posix(),
        "pdf": None,
        "warnings": warnings,
    }

    compiler = shutil.which("xelatex")
    if compiler is None:
        warnings.append("XeLaTeX is not installed; Markdown and TeX are available.")
        return result

    try:
        proc = subprocess.run(
            [compiler, "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", tex.name],
            cwd=folder,
            env={**os.environ, "openin_any": "p", "openout_any": "p"},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=30,
        )
        if proc.returncode == 0 and pdf.is_file():
            result["pdf"] = pdf.relative_to(workspace).as_posix()
        else:
            warnings.append("XeLaTeX compilation failed; Markdown and TeX are available.")
    except (OSError, subprocess.TimeoutExpired):
        warnings.append("XeLaTeX could not complete; Markdown and TeX are available.")
    finally:
        for suffix in [".aux", ".log"]:
            (folder / f"notes{suffix}").unlink(missing_ok=True)
        if result["pdf"] is None:
            pdf.unlink(missing_ok=True)
    return result
