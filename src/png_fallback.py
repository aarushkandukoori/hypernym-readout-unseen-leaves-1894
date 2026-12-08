"""Standard-library PNG renderer for the toy demo figure (synthetic data).

Used only when matplotlib is not installed. It draws two black and white line
panels with a built-in 5x7 bitmap font (text is shown in uppercase).
"""
import struct
import zlib

W, H = 900, 450

# 5x7 glyphs, one int per row, bit 4 is the leftmost pixel.
FONT = {
    "A": (14, 17, 17, 31, 17, 17, 17), "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (14, 17, 16, 16, 16, 17, 14), "D": (30, 17, 17, 17, 17, 17, 30),
    "E": (31, 16, 16, 30, 16, 16, 31), "F": (31, 16, 16, 30, 16, 16, 16),
    "G": (14, 17, 16, 23, 17, 17, 15), "H": (17, 17, 17, 31, 17, 17, 17),
    "I": (14, 4, 4, 4, 4, 4, 14), "J": (7, 2, 2, 2, 2, 18, 12),
    "K": (17, 18, 20, 24, 20, 18, 17), "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17), "N": (17, 17, 25, 21, 19, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14), "P": (30, 17, 17, 30, 16, 16, 16),
    "Q": (14, 17, 17, 17, 21, 18, 13), "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30), "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14), "V": (17, 17, 17, 17, 17, 10, 4),
    "W": (17, 17, 17, 21, 21, 21, 10), "X": (17, 17, 10, 4, 10, 17, 17),
    "Y": (17, 17, 10, 4, 4, 4, 4), "Z": (31, 1, 2, 4, 8, 16, 31),
    "0": (14, 17, 19, 21, 25, 17, 14), "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 2, 4, 8, 31), "3": (31, 2, 4, 2, 1, 17, 14),
    "4": (2, 6, 10, 18, 31, 2, 2), "5": (31, 16, 30, 1, 1, 17, 14),
    "6": (6, 8, 16, 30, 17, 17, 14), "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14), "9": (14, 17, 17, 15, 1, 2, 12),
    ".": (0, 0, 0, 0, 0, 12, 12), ",": (0, 0, 0, 0, 12, 4, 8),
    "(": (2, 4, 8, 8, 8, 4, 2), ")": (8, 4, 2, 2, 2, 4, 8),
    "=": (0, 0, 31, 0, 31, 0, 0), "-": (0, 0, 0, 31, 0, 0, 0),
    ":": (0, 12, 12, 0, 12, 12, 0), "/": (1, 1, 2, 4, 8, 16, 16),
}
STYLES = {1: (0, "filled"), 2: (8, "hollow"), 3: (3, "x")}


def _px(c, x, y, v=0):
    """Set one grayscale pixel if it is inside the canvas."""
    if 0 <= x < W and 0 <= y < H:
        c[y][x] = v


def _line(c, x0, y0, x1, y1, v=0, dash=0, thick=1):
    """Bresenham line. dash > 0 draws dash pixels on, dash pixels off."""
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    step = 0
    while True:
        if dash == 0 or (step // dash) % 2 == 0:
            for tx in range(thick):
                for ty in range(thick):
                    _px(c, x0 + tx, y0 + ty, v)
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy
        step += 1


def _text_width(s, scale=2):
    return 6 * scale * len(s)


def _text(c, x, y, s, scale=2, v=0):
    """Draw uppercase text with the bitmap font. Unknown characters are blank."""
    for ch in s.upper():
        glyph = FONT.get(ch)
        if glyph:
            for r, bits in enumerate(glyph):
                for col in range(5):
                    if bits & (1 << (4 - col)):
                        for dy in range(scale):
                            for dx in range(scale):
                                _px(c, x + col * scale + dx, y + r * scale + dy, v)
        x += 6 * scale


def _marker(c, x, y, kind):
    """Draw a 7x7 marker: filled square, hollow square or an x."""
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            edge = abs(dx) == 3 or abs(dy) == 3
            if kind == "filled" or (kind == "hollow" and edge):
                _px(c, x + dx, y + dy, 0)
            elif kind == "hollow":
                _px(c, x + dx, y + dy, 255)
            elif kind == "x" and abs(dx) == abs(dy):
                _px(c, x + dx, y + dy, 0)


def _panel(c, box, alphas, series, chance, title):
    """One line panel with a frame, ticks at 0, 0.5, 1 and an x label."""
    x0, y0, x1, y1 = box

    def X(a):
        return int(round(x0 + a * (x1 - x0)))

    def Y(v):
        return int(round(y1 - v * (y1 - y0)))

    _line(c, x0, y0, x1, y0)
    _line(c, x0, y1, x1, y1)
    _line(c, x0, y0, x0, y1)
    _line(c, x1, y0, x1, y1)
    for t in (0.0, 0.5, 1.0):
        lab = "%.1f" % t
        _line(c, X(t), y1, X(t), y1 + 5)
        _text(c, X(t) - _text_width(lab) // 2, y1 + 9, lab)
        _line(c, x0 - 5, Y(t), x0, Y(t))
        _text(c, x0 - 8 - _text_width(lab), Y(t) - 7, lab)
    if chance is not None:
        _line(c, x0, Y(chance), x1, Y(chance), v=150, dash=4)
    for k, ys in series:
        dash, kind = STYLES.get(k, (0, "x"))
        pts = [(X(a), Y(v)) for a, v in zip(alphas, ys)]
        for (ax_, ay_), (bx_, by_) in zip(pts, pts[1:]):
            _line(c, ax_, ay_, bx_, by_, dash=dash, thick=2)
        for px_, py_ in pts:
            _marker(c, px_, py_, kind)
    _text(c, (x0 + x1) // 2 - _text_width(title) // 2, y0 - 22, title)
    xl = "SHARED PARENT FRACTION ALPHA"
    _text(c, (x0 + x1) // 2 - _text_width(xl) // 2, y1 + 30, xl)


def _write_png(path, c):
    """Write an 8-bit grayscale PNG with zlib and struct only."""
    raw = b"".join(b"\x00" + bytes(row) for row in c)

    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def draw_figure(path, alphas, curves, chance, title):
    """Two panels (unseen-leaf parent accuracy, bound-leaf leaf accuracy) and a legend."""
    c = [bytearray(b"\xff" * W) for _ in range(H)]
    _text(c, W // 2 - _text_width(title) // 2, 10, title)
    ks = sorted(curves)
    _panel(c, (70, 70, 420, 330), alphas,
           [(k, curves[k]["unseen_parent"]) for k in ks], chance,
           "UNSEEN LEAVES: PARENT ACC")
    _panel(c, (530, 70, 880, 330), alphas,
           [(k, curves[k]["leaf"]) for k in ks], None,
           "BOUND LEAVES: LEAF ACC")
    lx, ly = 70, 390
    header = "K = BOUND LEAVES PER PARENT"
    _text(c, lx, ly, header)
    lx += _text_width(header) + 30
    for k in ks:
        dash, kind = STYLES.get(k, (0, "x"))
        _line(c, lx, ly + 7, lx + 40, ly + 7, dash=dash, thick=2)
        _marker(c, lx + 20, ly + 7, kind)
        lab = "K=%d" % k
        _text(c, lx + 50, ly, lab)
        lx += 50 + _text_width(lab) + 30
    _line(c, 70, 425, 110, 425, v=150, dash=4)
    _text(c, 120, 418, "RANDOM GUESS (1/4), LEFT PANEL")
    _write_png(path, c)
