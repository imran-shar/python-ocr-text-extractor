#!/usr/bin/env python3
"""OCR Text Extractor - Day 31.

A printed-text OCR pipeline built from scratch with the standard library:

    image -> grayscale -> Otsu binarisation -> despeckle
          -> line segmentation (row projection)
          -> character segmentation (column projection)
          -> template matching against an embedded 5x7 font
          -> text with a confidence score per character

Honest scope: the built-in engine is *template* OCR. It reads clean,
printed, uppercase-style text (signs, labels, rendered documents) very
well, and it is the same pipeline shape a real OCR system uses -
preprocess, segment, classify, score. It is not a general-purpose OCR
model: handwriting, photos at an angle, and fancy fonts will defeat it.

For real-world images, if the free Tesseract OCR engine is installed on
the machine, `--engine auto` (the default) uses it instead; the built-in
engine is the zero-install fallback. No API key, no model download, $0.

Supported inputs (decoded from scratch): PNG (8-bit grey/RGB/RGBA),
PPM/PGM (P2/P3/P5/P6) and uncompressed BMP (24/32-bit).

Usage:
    python3 ocr_text_extractor.py --demo
    python3 ocr_text_extractor.py sign.png
    python3 ocr_text_extractor.py sign.png --engine template --json
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
import zlib
from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Embedded 5x7 bitmap font (uppercase letters, digits, basic punctuation).
# Each glyph is 7 rows of 5 pixels; "1" = ink.
# --------------------------------------------------------------------------

FONT: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01111"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "00010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "01010", "00100", "00100", "00100", "01010", "10001"),
    "Y": ("10001", "01010", "00100", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ",": ("00000", "00000", "00000", "00000", "01100", "00100", "01000"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    "?": ("01110", "10001", "00001", "00110", "00100", "00000", "00100"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "'": ("00100", "00100", "01000", "00000", "00000", "00000", "00000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "+": ("00000", "00100", "00100", "01110", "00100", "00100", "00000"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    "%": ("11001", "11010", "00010", "00100", "01000", "01011", "10011"),
}

GLYPH_W, GLYPH_H = 5, 7
# A glyph further than this (of 35 pixels) from every template is unknown.
MAX_MATCH_DISTANCE = 12


# --------------------------------------------------------------------------
# Image loading (from scratch): PNG / PPM / PGM / BMP -> grayscale rows
# --------------------------------------------------------------------------

@dataclass
class GrayImage:
    width: int
    height: int
    pixels: list[list[int]]  # rows of 0..255, 0 = black


def _luminance(r: int, g: int, b: int) -> int:
    return (299 * r + 587 * g + 114 * b) // 1000


def load_pnm(data: bytes) -> GrayImage:
    """Parse PGM/PPM (P2/P3 ASCII, P5/P6 binary)."""
    tokens: list[bytes] = []
    idx = 0
    while len(tokens) < 4:
        while idx < len(data) and data[idx:idx + 1].isspace():
            idx += 1
        if data[idx:idx + 1] == b"#":
            while idx < len(data) and data[idx:idx + 1] not in b"\n\r":
                idx += 1
            continue
        start = idx
        while idx < len(data) and not data[idx:idx + 1].isspace():
            idx += 1
        tokens.append(data[start:idx])
    magic = tokens[0].decode("ascii")
    if magic not in ("P2", "P3", "P5", "P6"):
        raise ValueError(f"unsupported PNM format: {magic!r}")
    width, height, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    channels = 3 if magic in ("P3", "P6") else 1
    count = width * height * channels
    if magic in ("P5", "P6"):
        idx += 1  # single whitespace after maxval
        raw = data[idx:idx + count]
        if len(raw) < count:
            raise ValueError("truncated PNM pixel data")
        values = list(raw)
    else:
        values = [int(v) for v in data[idx:].split()[:count]]
        if len(values) < count:
            raise ValueError("truncated PNM pixel data")
    if maxval != 255:
        values = [v * 255 // maxval for v in values]
    pixels: list[list[int]] = []
    pos = 0
    for _ in range(height):
        row = []
        for _ in range(width):
            if channels == 3:
                row.append(_luminance(values[pos], values[pos + 1], values[pos + 2]))
                pos += 3
            else:
                row.append(values[pos])
                pos += 1
        pixels.append(row)
    return GrayImage(width, height, pixels)


def load_bmp(data: bytes) -> GrayImage:
    """Parse an uncompressed 24/32-bit BMP."""
    if data[:2] != b"BM" or len(data) < 54:
        raise ValueError("not a BMP file")
    offset = struct.unpack_from("<I", data, 10)[0]
    width = struct.unpack_from("<i", data, 18)[0]
    raw_height = struct.unpack_from("<i", data, 22)[0]
    bpp = struct.unpack_from("<H", data, 28)[0]
    if bpp not in (24, 32):
        raise ValueError(f"unsupported BMP bit depth: {bpp}")
    top_down = raw_height < 0
    height = abs(raw_height)
    bytes_per_px = bpp // 8
    row_size = ((bpp * width + 31) // 32) * 4
    pixels: list[list[int]] = []
    for y in range(height):
        src_y = y if top_down else height - 1 - y
        base = offset + src_y * row_size
        row = []
        for x in range(width):
            p = base + x * bytes_per_px
            b, g, r = data[p], data[p + 1], data[p + 2]
            row.append(_luminance(r, g, b))
        pixels.append(row)
    return GrayImage(width, height, pixels)


def load_png(data: bytes) -> GrayImage:
    """Parse an 8-bit PNG (grey, RGB or RGBA, non-interlaced)."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    pos = 8
    width = height = bit_depth = color_type = None
    idat = b""
    while pos < len(data):
        length = struct.unpack_from(">I", data, pos)[0]
        chunk_type = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack_from(">IIBB", chunk, 0)
            interlace = chunk[12]
            if interlace:
                raise ValueError("interlaced PNG not supported")
        elif chunk_type == b"IDAT":
            idat += chunk
        elif chunk_type == b"IEND":
            break
        pos += 12 + length
    if width is None or bit_depth != 8 or color_type not in (0, 2, 6):
        raise ValueError(
            f"unsupported PNG (bit_depth={bit_depth}, color_type={color_type}); "
            "8-bit grey/RGB/RGBA only"
        )
    channels = {0: 1, 2: 3, 6: 4}[color_type]
    raw = zlib.decompress(idat)
    stride = width * channels
    rows: list[bytearray] = []
    prev = bytearray(stride)
    p = 0
    for _ in range(height):
        filter_type = raw[p]
        line = bytearray(raw[p + 1:p + 1 + stride])
        p += 1 + stride
        for i in range(stride):
            left = line[i - channels] if i >= channels else 0
            up = prev[i]
            up_left = prev[i - channels] if i >= channels else 0
            if filter_type == 1:
                line[i] = (line[i] + left) & 0xFF
            elif filter_type == 2:
                line[i] = (line[i] + up) & 0xFF
            elif filter_type == 3:
                line[i] = (line[i] + (left + up) // 2) & 0xFF
            elif filter_type == 4:
                pa = abs(up - up_left)
                pb = abs(left - up_left)
                pc = abs(left + up - 2 * up_left)
                predictor = left if (pa <= pb and pa <= pc) else (up if pb <= pc else up_left)
                line[i] = (line[i] + predictor) & 0xFF
            elif filter_type != 0:
                raise ValueError(f"unsupported PNG filter: {filter_type}")
        rows.append(line)
        prev = line
    pixels: list[list[int]] = []
    for line in rows:
        row = []
        for x in range(width):
            i = x * channels
            if channels == 1:
                row.append(line[i])
            else:
                alpha = line[i + 3] if channels == 4 else 255
                # Composite over white so transparent pixels read as paper.
                r = (line[i] * alpha + 255 * (255 - alpha)) // 255
                g = (line[i + 1] * alpha + 255 * (255 - alpha)) // 255
                b = (line[i + 2] * alpha + 255 * (255 - alpha)) // 255
                row.append(_luminance(r, g, b))
        pixels.append(row)
    return GrayImage(width, height, pixels)


def load_image(path: str) -> GrayImage:
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return load_png(data)
    if data[:2] == b"BM":
        return load_bmp(data)
    if data[:2] in (b"P2", b"P3", b"P5", b"P6"):
        return load_pnm(data)
    raise ValueError("unsupported image format (use PNG, PPM/PGM or BMP)")


def save_pgm(image: GrayImage, path: str) -> None:
    header = f"P5\n{image.width} {image.height}\n255\n".encode("ascii")
    body = bytes(v for row in image.pixels for v in row)
    with open(path, "wb") as fh:
        fh.write(header + body)


# --------------------------------------------------------------------------
# Preprocessing: Otsu binarisation, inversion, despeckle
# --------------------------------------------------------------------------

def otsu_threshold(image: GrayImage) -> int:
    """Otsu's method: threshold that maximises between-class variance."""
    hist = [0] * 256
    for row in image.pixels:
        for v in row:
            hist[v] += 1
    total = image.width * image.height
    sum_all = sum(i * hist[i] for i in range(256))
    best_t, best_var = 127, -1.0
    weight_bg = 0
    sum_bg = 0
    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_all - sum_bg) / weight_fg
        var = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var > best_var:
            best_var, best_t = var, t
    return best_t


def binarise(image: GrayImage) -> list[list[bool]]:
    """Return ink mask (True = ink). White-on-black images are inverted
    automatically by checking the border, which is almost always paper."""
    threshold = otsu_threshold(image)
    mask = [[v <= threshold for v in row] for row in image.pixels]
    border = (
        mask[0] + mask[-1]
        + [row[0] for row in mask] + [row[-1] for row in mask]
    )
    if border and sum(border) > len(border) / 2:
        mask = [[not v for v in row] for row in mask]
    return mask


def despeckle(mask: list[list[bool]]) -> list[list[bool]]:
    """Remove isolated ink pixels (salt noise) with no ink neighbours."""
    h = len(mask)
    w = len(mask[0]) if h else 0
    out = [row[:] for row in mask]
    for y in range(h):
        for x in range(w):
            if not mask[y][x]:
                continue
            neighbours = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == dy == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny][nx]:
                        neighbours += 1
            if neighbours == 0:
                out[y][x] = False
    return out


# --------------------------------------------------------------------------
# Segmentation + template matching
# --------------------------------------------------------------------------

def _runs(flags: list[bool]) -> list[tuple[int, int]]:
    """Contiguous True runs as (start, end_exclusive)."""
    runs = []
    start = None
    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(flags)))
    return runs


def _normalise(cell: list[list[bool]]) -> tuple[str, ...]:
    """Resample a glyph cell to 5x7 by majority vote per block.

    Columns are cropped to the ink, but rows are NOT: the cell is the
    full line band, so vertical position survives - that is what tells
    "." (bottom) from "-" (middle) from "'" (top)."""
    cols = [x for row in cell for x, v in enumerate(row) if v]
    if not cell or not cols:
        return tuple("00000" for _ in range(GLYPH_H))
    top, bottom = 0, len(cell)
    left, right = min(cols), max(cols) + 1
    crop_h, crop_w = bottom - top, right - left
    out = []
    for gy in range(GLYPH_H):
        y0 = top + gy * crop_h // GLYPH_H
        y1 = max(y0 + 1, top + (gy + 1) * crop_h // GLYPH_H)
        line = ""
        for gx in range(GLYPH_W):
            x0 = left + gx * crop_w // GLYPH_W
            x1 = max(x0 + 1, left + (gx + 1) * crop_w // GLYPH_W)
            block = [cell[y][x] for y in range(y0, y1) for x in range(x0, x1)]
            line += "1" if sum(block) * 2 >= len(block) else "0"
        out.append(line)
    return tuple(out)


_TEMPLATES: dict[str, tuple[str, ...]] = {
    ch: _normalise([[c == "1" for c in row] for row in glyph])
    for ch, glyph in FONT.items()
}


def _ink_aspect(cell: list[list[bool]]) -> float:
    """Width/height of the ink bounding box (1.0 for an empty cell)."""
    rows = [y for y, row in enumerate(cell) if any(row)]
    cols = [x for row in cell for x, v in enumerate(row) if v]
    if not rows or not cols:
        return 1.0
    return (max(cols) - min(cols) + 1) / (max(rows) - min(rows) + 1)


_TEMPLATE_ASPECTS: dict[str, float] = {
    ch: _ink_aspect([[c == "1" for c in row] for row in glyph])
    for ch, glyph in FONT.items()
}


def match_glyph(cell: list[list[bool]]) -> tuple[str, float]:
    """Best template for one segmented glyph + confidence in [0, 1]."""
    glyph = _normalise(cell)
    aspect = _ink_aspect(cell)
    best_ch, best_dist = "?", GLYPH_W * GLYPH_H + 1
    for ch, template in _TEMPLATES.items():
        dist = sum(
            a != b
            for row_g, row_t in zip(glyph, template)
            for a, b in zip(row_g, row_t)
        )
        # Width normalisation erases aspect ratio, so charge for it
        # separately: a wide solid blob must not match a narrow "!".
        dist += round(8 * abs(math.log2(aspect / _TEMPLATE_ASPECTS[ch])))
        if dist < best_dist:
            best_ch, best_dist = ch, dist
    confidence = 1.0 - best_dist / (GLYPH_W * GLYPH_H)
    if best_dist > MAX_MATCH_DISTANCE:
        return "?", confidence
    return best_ch, confidence


@dataclass
class OcrResult:
    text: str
    engine: str
    mean_confidence: float
    characters: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "engine": self.engine,
            "mean_confidence": round(self.mean_confidence, 3),
            "characters": self.characters,
        }


def ocr_template(image: GrayImage) -> OcrResult:
    """Built-in template OCR: segment lines/characters, match each glyph."""
    mask = despeckle(binarise(image))
    if not mask or not any(any(row) for row in mask):
        return OcrResult(text="", engine="template", mean_confidence=0.0)
    row_has_ink = [any(row) for row in mask]
    lines_out: list[str] = []
    characters: list[dict] = []
    confidences: list[float] = []
    for top, bottom in _runs(row_has_ink):
        line_height = bottom - top
        col_has_ink = [
            any(mask[y][x] for y in range(top, bottom))
            for x in range(image.width)
        ]
        glyph_runs = _runs(col_has_ink)
        # A space is a gap clearly wider than normal letter spacing.
        space_gap = max(3, round(line_height * 0.62))
        text = ""
        prev_end: int | None = None
        for left, right in glyph_runs:
            if prev_end is not None and left - prev_end >= space_gap and text:
                text += " "
            cell = [row[left:right] for row in mask[top:bottom]]
            ch, conf = match_glyph(cell)
            text += ch
            confidences.append(conf)
            characters.append(
                {"char": ch, "confidence": round(conf, 3),
                 "x": left, "y": top, "width": right - left,
                 "height": line_height}
            )
            prev_end = right
        if text.strip():
            lines_out.append(text.strip())
    mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
    return OcrResult(
        text="\n".join(lines_out),
        engine="template",
        mean_confidence=mean_conf,
        characters=characters,
    )


# --------------------------------------------------------------------------
# Optional Tesseract backend (real-world images, if installed)
# --------------------------------------------------------------------------

def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def ocr_tesseract(path: str) -> OcrResult:
    proc = subprocess.run(
        ["tesseract", path, "stdout"],
        capture_output=True, text=True, timeout=60, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"tesseract failed: {proc.stderr.strip()}")
    return OcrResult(
        text=proc.stdout.strip(), engine="tesseract", mean_confidence=0.0
    )


def choose_engine(requested: str) -> str:
    if requested == "template":
        return "template"
    if requested == "tesseract":
        if not tesseract_available():
            raise RuntimeError(
                "tesseract is not installed; use --engine template "
                "or install tesseract-ocr (free)"
            )
        return "tesseract"
    if requested == "auto":
        return "tesseract" if tesseract_available() else "template"
    raise ValueError(f"unknown engine: {requested!r}")


def ocr_file(path: str, engine: str = "auto") -> OcrResult:
    chosen = choose_engine(engine)
    if chosen == "tesseract":
        return ocr_tesseract(path)
    return ocr_template(load_image(path))


# --------------------------------------------------------------------------
# Sample rendering (for the demo and for tests)
# --------------------------------------------------------------------------

def render_text(text: str, scale: int = 3, padding: int = 12,
                ink: int = 0, paper: int = 255) -> GrayImage:
    """Render uppercase text with the embedded font into a grayscale image."""
    lines = text.upper().split("\n")
    char_advance = (GLYPH_W + 1) * scale
    space_advance = 6 * scale
    line_advance = (GLYPH_H + 3) * scale

    def line_width(line: str) -> int:
        return sum(space_advance if c == " " else char_advance for c in line)

    width = max((line_width(line) for line in lines), default=0) + 2 * padding
    height = line_advance * len(lines) + 2 * padding
    pixels = [[paper] * width for _ in range(height)]
    for li, line in enumerate(lines):
        x = padding
        y0 = padding + li * line_advance
        for c in line:
            if c == " ":
                x += space_advance
                continue
            glyph = FONT.get(c)
            if glyph is None:
                x += char_advance
                continue
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "1":
                        for dy in range(scale):
                            for dx in range(scale):
                                pixels[y0 + gy * scale + dy][x + gx * scale + dx] = ink
            x += char_advance
    return GrayImage(width, height, pixels)


DEMO_TEXT = "EXIT 42\nPLATFORM 9\nNO ENTRY!"


def run_demo() -> OcrResult:
    image = render_text(DEMO_TEXT, scale=3)
    save_pgm(image, "demo_input.pgm")
    print("Wrote demo_input.pgm (a rendered sign). Reading it back...\n")
    result = ocr_template(image)
    print(result.text)
    print(f"\nengine={result.engine}  "
          f"mean confidence={result.mean_confidence:.3f}  "
          f"characters={len(result.characters)}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OCR text extractor (Day 31)")
    parser.add_argument("image", nargs="?", help="PNG / PPM / PGM / BMP image")
    parser.add_argument("--demo", action="store_true",
                        help="render a sample sign and read it back")
    parser.add_argument("--engine", default="auto",
                        choices=["auto", "template", "tesseract"],
                        help="auto = tesseract if installed, else built-in")
    parser.add_argument("--json", action="store_true",
                        help="print text + per-character confidence as JSON")
    args = parser.parse_args(argv)
    if args.demo:
        run_demo()
        return 0
    if not args.image:
        parser.error("give an image path, or use --demo")
    try:
        result = ocr_file(args.image, engine=args.engine)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(result.text)
        print(f"\n[engine={result.engine} "
              f"mean confidence={result.mean_confidence:.3f}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
