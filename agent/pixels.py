"""Five-by-seven lettering packed into two rows of terminal cells."""

# One five-bit row per number. A sixth, empty column separates adjacent letters.
_GLYPHS = {
    "А": (14, 17, 17, 31, 17, 17, 17),
    "Б": (31, 16, 16, 30, 17, 17, 30),
    "В": (30, 17, 17, 30, 17, 17, 30),
    "Д": (7, 9, 9, 9, 9, 31, 17),
    "Е": (31, 16, 16, 30, 16, 16, 31),
    "Ж": (21, 21, 21, 14, 21, 21, 21),
    "З": (14, 17, 1, 6, 1, 17, 14),
    "И": (17, 17, 19, 21, 25, 17, 17),
    "Й": (10, 4, 17, 19, 21, 25, 17),
    "К": (17, 18, 20, 24, 20, 18, 17),
    "Л": (7, 9, 9, 9, 9, 9, 17),
    "М": (17, 27, 21, 21, 17, 17, 17),
    "Н": (17, 17, 17, 31, 17, 17, 17),
    "О": (14, 17, 17, 17, 17, 17, 14),
    "П": (31, 17, 17, 17, 17, 17, 17),
    "Р": (30, 17, 17, 30, 16, 16, 16),
    "С": (14, 17, 16, 16, 16, 17, 14),
    "Т": (31, 4, 4, 4, 4, 4, 4),
    "У": (17, 17, 17, 15, 1, 1, 14),
    "Ф": (4, 14, 21, 21, 21, 14, 4),
    "Ц": (18, 18, 18, 18, 18, 31, 1),
    "Ч": (17, 17, 17, 15, 1, 1, 1),
    "Ш": (21, 21, 21, 21, 21, 21, 31),
    "Ы": (17, 17, 17, 25, 21, 21, 25),
    "Ь": (16, 16, 16, 30, 17, 17, 30),
    "Э": (14, 17, 1, 15, 1, 17, 14),
    "Я": (15, 17, 17, 15, 5, 9, 17),
    "Y": (17, 17, 10, 4, 4, 4, 4),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "G": (14, 17, 16, 23, 17, 17, 14),
    "N": (17, 25, 25, 21, 19, 19, 17),
    "+": (0, 4, 4, 31, 4, 4, 0),
    "-": (0, 0, 0, 31, 0, 0, 0),
}
_GLYPHS.update(A=_GLYPHS["А"], M=_GLYPHS["М"], E=_GLYPHS["Е"], T=_GLYPHS["Т"])
_DOTS = ((1, 8), (2, 16), (4, 32), (64, 128))


def pixels(text: str) -> str:
    lines = ["", ""]
    for index, char in enumerate(text):
        if index and char != " " and text[index - 1] != " ":
            lines = [line + " " for line in lines]
        if char == " ":
            lines = [line + "   " for line in lines]
            continue
        rows = (*_GLYPHS[char], 0)
        for half in range(2):
            for x in (0, 2, 4):
                dots = 0
                for y, (left, right) in enumerate(_DOTS):
                    row = rows[4 * half + y] << 1
                    if row & (32 >> x):
                        dots |= left
                    if row & (16 >> x):
                        dots |= right
                lines[half] += chr(0x2800 + dots) if dots else " "
    return "\n".join(lines)
