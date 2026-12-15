"""Compact bitmap headings using solid terminal half blocks."""

# Each digit is one three-bit scanline. Wider glyphs use five-bit rows.
_ROWS = {
    "А": "25755",
    "В": "65656",
    "Е": "74647",
    "Н": "55755",
    "О": "75557",
    "П": "75555",
    "Р": "75744",
    "Т": "72222",
    "У": "55717",
    "Ч": "55711",
    "Ь": "44657",
    "Я": "75735",
    "G": "74757",
}
_ROWS.update(A=_ROWS["А"], E=_ROWS["Е"], T=_ROWS["Т"])
_WIDE = {
    "И": (17, 19, 21, 25, 17),
    "Й": (4, 17, 19, 21, 25),
    "Д": (14, 10, 10, 31, 17),
    "Ж": (21, 21, 14, 21, 21),
    "М": (17, 27, 21, 17, 17),
    "N": (17, 25, 21, 19, 17),
}


def pixels(text: str) -> str:
    glyphs = []
    for char in text:
        if char in _WIDE:
            glyphs.append([f"{row:05b}" for row in _WIDE[char]])
        else:
            glyphs.append([f"{int(row):03b}" for row in _ROWS[char]])
    rows = [" ".join(line) for line in zip(*glyphs, strict=True)]
    rows.append("0" * len(rows[0]))
    return "\n".join(
        "".join(" ▄▀█"[2 * (a == "1") + (b == "1")] for a, b in zip(top, bottom, strict=True))
        for top, bottom in zip(rows[::2], rows[1::2], strict=True)
    )
