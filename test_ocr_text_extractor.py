"""Tests for the Day 31 OCR Text Extractor. Run: python3 -m pytest -q
(or plain unittest: python3 -m unittest -v). No third-party deps needed."""

import struct
import unittest
import zlib
from unittest import mock

import ocr_text_extractor as ocr


def read(text, **kwargs):
    return ocr.ocr_template(ocr.render_text(text, **kwargs))


class TestReading(unittest.TestCase):
    def test_demo_sign(self):
        result = read(ocr.DEMO_TEXT, scale=3)
        self.assertEqual(result.text, ocr.DEMO_TEXT)
        self.assertEqual(result.mean_confidence, 1.0)

    def test_single_line_with_spaces(self):
        self.assertEqual(read("HELLO WORLD", scale=3).text, "HELLO WORLD")

    def test_digits(self):
        self.assertEqual(read("ROOM 101", scale=3).text, "ROOM 101")

    def test_punctuation(self):
        self.assertEqual(read("STOP! GO?", scale=3).text, "STOP! GO?")

    def test_every_glyph_round_trips(self):
        # Each character in the font, inside a line of text (where its
        # vertical position is defined), reads back as itself.
        for ch in ocr.FONT:
            with self.subTest(ch=ch):
                self.assertEqual(read(f"A{ch}A", scale=3).text, f"A{ch}A")

    def test_punctuation_position_matters(self):
        # "." vs "-" vs "'" differ only by vertical position in the line.
        self.assertEqual(read("TIME: 9", scale=3).text, "TIME: 9")
        self.assertEqual(read("A=B", scale=3).text, "A=B")
        self.assertEqual(read("WELL-DONE.", scale=3).text, "WELL-DONE.")

    def test_lowercase_input_renders_uppercase(self):
        self.assertEqual(read("exit", scale=3).text, "EXIT")

    def test_scale_invariance(self):
        for scale in (1, 2, 3, 5, 8):
            with self.subTest(scale=scale):
                self.assertEqual(read("SCALE 7", scale=scale).text, "SCALE 7")

    def test_multiple_lines_keep_order(self):
        self.assertEqual(read("ONE\nTWO\nTHREE", scale=2).text,
                         "ONE\nTWO\nTHREE")

    def test_blank_image(self):
        blank = ocr.GrayImage(40, 20, [[255] * 40 for _ in range(20)])
        result = ocr.ocr_template(blank)
        self.assertEqual(result.text, "")
        self.assertEqual(result.mean_confidence, 0.0)

    def test_character_boxes_reported(self):
        result = read("AB", scale=3)
        self.assertEqual([c["char"] for c in result.characters], ["A", "B"])
        self.assertLess(result.characters[0]["x"], result.characters[1]["x"])
        self.assertTrue(all(c["confidence"] == 1.0
                            for c in result.characters))

    def test_unknown_blob_is_question_mark(self):
        # A solid block matches no letter well enough -> "?", not a guess.
        pixels = [[255] * 60 for _ in range(40)]
        for y in range(10, 31):
            for x in range(15, 46):
                pixels[y][x] = 0
        result = ocr.ocr_template(ocr.GrayImage(60, 40, pixels))
        self.assertEqual(result.text, "?")
        self.assertLess(result.mean_confidence, 0.8)


class TestPreprocessing(unittest.TestCase):
    def test_otsu_separates_grey_text(self):
        image = ocr.render_text("GREY", scale=3, ink=110, paper=210)
        self.assertEqual(ocr.ocr_template(image).text, "GREY")

    def test_white_on_black_is_inverted(self):
        image = ocr.render_text("NIGHT", scale=3, ink=255, paper=0)
        self.assertEqual(ocr.ocr_template(image).text, "NIGHT")

    def test_salt_noise_removed(self):
        image = ocr.render_text("CLEAN", scale=3)
        for x, y in [(2, 2), (image.width - 3, 3), (5, image.height - 3),
                     (image.width // 2, 2)]:
            image.pixels[y][x] = 0  # isolated specks
        self.assertEqual(ocr.ocr_template(image).text, "CLEAN")

    def test_pepper_holes_tolerated(self):
        image = ocr.render_text("HOLES", scale=4)
        # Punch single-pixel holes inside strokes.
        punched = 0
        for y in range(image.height):
            for x in range(image.width):
                if image.pixels[y][x] == 0 and (x + y) % 17 == 0:
                    image.pixels[y][x] = 255
                    punched += 1
        self.assertGreater(punched, 0)
        self.assertEqual(ocr.ocr_template(image).text, "HOLES")

    def test_otsu_threshold_between_classes(self):
        image = ocr.render_text("AB", scale=3, ink=40, paper=220)
        t = ocr.otsu_threshold(image)
        self.assertGreaterEqual(t, 40)
        self.assertLess(t, 220)

    def test_despeckle_keeps_connected_ink(self):
        mask = [[False] * 5 for _ in range(5)]
        mask[1][1] = mask[1][2] = mask[2][1] = True  # connected blob
        mask[4][4] = True                            # isolated speck
        out = ocr.despeckle(mask)
        self.assertTrue(out[1][1] and out[1][2] and out[2][1])
        self.assertFalse(out[4][4])


class TestImageFormats(unittest.TestCase):
    def test_pgm_round_trip(self):
        image = ocr.render_text("PGM 5", scale=3)
        data = (f"P5\n{image.width} {image.height}\n255\n".encode()
                + bytes(v for row in image.pixels for v in row))
        loaded = ocr.load_pnm(data)
        self.assertEqual(ocr.ocr_template(loaded).text, "PGM 5")

    def test_ppm_ascii(self):
        image = ocr.render_text("PPM", scale=2)
        body = " ".join(f"{v} {v} {v}" for row in image.pixels for v in row)
        data = f"P3\n{image.width} {image.height}\n255\n{body}".encode()
        self.assertEqual(ocr.ocr_template(ocr.load_pnm(data)).text, "PPM")

    def test_png_rgb_with_filters(self):
        image = ocr.render_text("PNG 9", scale=3)
        w, h = image.width, image.height
        raw = b""
        for row in image.pixels:
            raw += b"\x00" + b"".join(bytes([v, v, v]) for v in row)

        def chunk(kind, payload):
            return (struct.pack(">I", len(payload)) + kind + payload
                    + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw))
               + chunk(b"IEND", b""))
        self.assertEqual(ocr.ocr_template(ocr.load_png(png)).text, "PNG 9")

    def test_bmp_24bit(self):
        image = ocr.render_text("BMP", scale=3)
        w, h = image.width, image.height
        row_size = ((24 * w + 31) // 32) * 4
        body = b""
        for row in reversed(image.pixels):  # BMP rows are bottom-up
            line = b"".join(bytes([v, v, v]) for v in row)
            body += line + b"\x00" * (row_size - len(line))
        header = (b"BM" + struct.pack("<IHHI", 54 + len(body), 0, 0, 54)
                  + struct.pack("<IiiHH", 40, w, h, 1, 24)
                  + b"\x00" * 24)
        self.assertEqual(ocr.ocr_template(ocr.load_bmp(header + body)).text,
                         "BMP")

    def test_unsupported_format_rejected(self):
        with self.assertRaises(ValueError):
            ocr.load_png(b"not a png at all")

    def test_truncated_pnm_rejected(self):
        with self.assertRaises(ValueError):
            ocr.load_pnm(b"P5\n10 10\n255\n\x00\x01")


class TestEngineChoice(unittest.TestCase):
    def test_template_always_available(self):
        self.assertEqual(ocr.choose_engine("template"), "template")

    def test_auto_falls_back_without_tesseract(self):
        with mock.patch.object(ocr.shutil, "which", return_value=None):
            self.assertEqual(ocr.choose_engine("auto"), "template")

    def test_auto_prefers_tesseract_when_installed(self):
        with mock.patch.object(ocr.shutil, "which",
                               return_value="/usr/bin/tesseract"):
            self.assertEqual(ocr.choose_engine("auto"), "tesseract")

    def test_tesseract_requested_but_missing(self):
        with mock.patch.object(ocr.shutil, "which", return_value=None):
            with self.assertRaises(RuntimeError):
                ocr.choose_engine("tesseract")

    def test_unknown_engine_rejected(self):
        with self.assertRaises(ValueError):
            ocr.choose_engine("magic")


class TestResultShape(unittest.TestCase):
    def test_to_dict_is_json_ready(self):
        import json
        payload = read("OK 1", scale=3).to_dict()
        json.dumps(payload)  # must not raise
        self.assertEqual(payload["text"], "OK 1")
        self.assertEqual(payload["engine"], "template")
        self.assertEqual(len(payload["characters"]), 3)


if __name__ == "__main__":
    unittest.main()
