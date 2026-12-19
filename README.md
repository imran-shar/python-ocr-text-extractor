# OCR Text Extractor — Day 31

Reads printed text out of an image — a sign, a label, a rendered
document — with only the Python standard library. No installs, no API
keys, no model downloads, $0. Day 31 of a daily AI & CS mini-projects
series, and the first of a client/FYP-themed extension: printed-English
OCR is a core skill for the Smart Vision Assistant final-year project.

## How it works

The pipeline is the same shape a real OCR system uses, built from
scratch so every stage is visible:

1. **Decode** the image by hand — PNG (8-bit grey/RGB/RGBA, all five
   filter types), PPM/PGM and uncompressed BMP, no imaging library.
2. **Binarise** with Otsu's method (the threshold that maximises
   between-class variance), so grey text on grey paper still separates.
   White-on-black images are detected from the border and inverted.
3. **Despeckle** — isolated ink pixels (salt noise) are removed.
4. **Segment** lines by row projection and characters by column
   projection; wide gaps become spaces.
5. **Classify** each glyph by template matching against an embedded
   5×7 bitmap font (A–Z, 0–9, basic punctuation), resampled by majority
   vote so any print size works. Vertical position is preserved, which
   is what tells `.` (bottom) from `-` (middle) from `'` (top), and an
   aspect-ratio penalty stops a wide blob matching a narrow `!`.
6. **Score** every character with a confidence, and report `?` instead
   of guessing when nothing matches well enough.

## Honest limits

The built-in engine is **template OCR**: it reads clean, printed,
uppercase-style text very well, and that is all it claims. Handwriting,
angled photos, fancy fonts and lowercase letterforms will defeat it —
output is always uppercase. For real-world images, install the free
[Tesseract OCR](https://github.com/tesseract-ocr/tesseract) engine and
`--engine auto` (the default) will use it automatically; the built-in
engine is the zero-install fallback, and the preprocessing/segmentation
stages above are exactly what you'd feed a stronger recogniser.

## Run it

```bash
python ocr_text_extractor.py --demo                     # render a sign, read it back
python ocr_text_extractor.py demo_input.pgm             # read the sample sign
python ocr_text_extractor.py sign.png --json            # text + per-character confidence
python ocr_text_extractor.py sign.png --engine template # force the built-in engine
```

Demo output:

```text
EXIT 42
PLATFORM 9
NO ENTRY!

engine=template  mean confidence=1.000  characters=23
```

## Tests

```bash
python -m unittest -v   # 30 tests, standard library only
```

Covered: every glyph in the font inside a line, punctuation position
(`TIME: 9`, `A=B`, `WELL-DONE.`), scale invariance (1×–8×), multi-line
order, grey-on-grey text, white-on-black inversion, salt noise, pepper
holes, blank images, unknown blobs returning `?`, PNG/PPM/PGM/BMP
decoding, and engine selection with/without Tesseract installed.

Two real bugs were caught by these tests while building: cropping
glyphs to their ink destroyed vertical position, so `:`/`-`/`=` all
read as `.` — fixed by keeping the full line band; and width
normalisation erased aspect ratio, so a solid blob matched `!` —
fixed with the aspect-ratio penalty.
