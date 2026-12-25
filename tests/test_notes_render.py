from pathlib import Path
from unittest.mock import patch

from skills.notes.render import write_notes


def test_notes_render_escapes_prose_and_preserves_display_math(tmp_path: Path) -> None:
    source = "# Вероятность\n\n## Формула\n\nCost: $5 & 1% \\input{private}\n\n$$\n\\frac{X_n}{\\sqrt{n}}\n$$"
    with patch("skills.notes.render.shutil.which", return_value=None):
        result = write_notes(tmp_path, source)
    assert (tmp_path / result["markdown"]).read_text(encoding="utf-8") == source
    tex = (tmp_path / result["tex"]).read_text(encoding="utf-8")
    assert r"\section*{Вероятность}" in tex
    assert r"\section{Формула}" in tex
    assert r"Cost: \$5 \& 1\% \textbackslash{}input\{private\}" in tex
    assert r"\frac{X_n}{\sqrt{n}}" in tex
    assert result["pdf"] is None
    assert len(result["warnings"]) == 1


def test_notes_render_rejects_unsafe_math_and_uses_unique_directories(tmp_path: Path) -> None:
    source = "$$ \\input{/etc/passwd} $$\n\n$$ ^^5cinput{file} $$\n\n$$x $$"
    with patch("skills.notes.render.shutil.which", return_value=None):
        first = write_notes(tmp_path, source)
        second = write_notes(tmp_path, source)
    assert first["tex"] != second["tex"]
    tex = (tmp_path / first["tex"]).read_text(encoding="utf-8")
    assert r"\input" not in tex
    assert "^^" not in tex
    assert r"\[" + "\nx\n" + r"\]" in tex
    assert len(first["warnings"]) == 3
