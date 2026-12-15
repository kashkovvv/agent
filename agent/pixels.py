"""Small bitmap lettering for terminal controls. Each hex digit encodes one row."""

_ROWS = {
    "А": "699F9",
    "Б": "F8E9E",
    "В": "E9E9E",
    "Г": "F8888",
    "Е": "F8E8F",
    "З": "E161E",
    "И": "9BD99",
    "Й": "60BD9",
    "К": "9ACA9",
    "Н": "99F99",
    "О": "69996",
    "П": "F9999",
    "Р": "E9E88",
    "С": "78887",
    "Т": "72222",
    "У": "9962C",
    "Х": "99699",
    "Ц": "999F1",
    "Ч": "99711",
    "Ь": "88E9E",
    "Э": "E171E",
    "Ю": "BDFDB",
    "Я": "79759",
    "Y": "99622",
    "A": "699F9",
    "L": "8888F",
    "+": "02720",
    "-": "00700",
    ">": "8CEC8",
}


_WIDE = {
    "Ж": (21, 21, 14, 21, 21),
    "Ш": (21, 21, 21, 21, 31),
    "М": (17, 27, 21, 17, 17),
    "M": (17, 27, 21, 17, 17),
    "Д": (14, 10, 10, 31, 17),
    "Ы": (17, 17, 29, 21, 29),
    "Ф": (14, 21, 21, 14, 4),
    "Л": (7, 9, 9, 9, 17),
}


def _row(char: str, i: int) -> str:
    if char == " ":
        return " "
    if char in _WIDE:
        return f"{_WIDE[char][i]:05b}"
    return f"{int(_ROWS[char][i], 16):04b}"


def pixels(text: str) -> str:
    """Pack pairs of rows into upper and lower half blocks."""
    rows = [" ".join(_row(c, i) for c in text) for i in range(5)]
    rows.append("0" * len(rows[0]))
    return "\n".join(
        "".join(" ▄▀█"[2 * (a == "1") + (b == "1")] for a, b in zip(top, bottom, strict=True))
        for top, bottom in zip(rows[::2], rows[1::2], strict=True)
    )
