# Irenaeus-Kraken-htr

Handwritten text recognition (HTR) pipeline and fine-tuned **Kraken** (`>=7.1.0`, **PP-OCRv6 small**) model for **2nd–4th century CE early Christian Greek papyri**, producing strict diplomatic *scriptio continua* transcriptions in Unicode NFD.

## Overview

- **Non-binarized input:** Trains and predicts on RGB line images rather than 1-bit binarized scans to preserve faint ink strokes and distinguish ink from papyrus fibers.
- **Two-stage training:**
  1. **Stage A (Warm-start):** 4th–5th c. CE Greek biblical majuscule parchment codices (`GA01`, `GA03`, `GA05`, `GA06`, `GA032`) using INTF/IGNTP TEI aligned to open IIIF and NTVMR imagery.
  2. **Stage B (Fine-tuning):** 2nd–4th c. CE Christian Greek papyri across major codices (`P45`, `P46`, `P47`, `P66`, `P72`, `P75`), Oxyrhynchus NT fragments (`P1`–`P115`), and DCLP / Oxford SDS fragments (`P.Oxy. 1828`, `3527`, `3528`, `4706`, `5306`, `3857`), evaluated with manuscript-level seen/unseen splits.
- **Transcription convention:** Uppercase Greek (`Α–Ω`, unified `Σ` `U+03A3`) in Unicode NFD, visible ink only (editorial spaces, accents, and `[...]` restorations stripped), with Leiden combining underdot (`\u0323`), *nomina sacra* overline (`\u0304`), diaeresis (`\u0308`), high stop (`·`), apostrophe (`ʼ`), lacuna (`…`), and illegible trace (`.`).
- **Outputs & compatibility:** Runs alongside Kraken's `blla` segmenter via `notebooks/03_inference_and_export.ipynb`, the `kraken` CLI, or eScriptorium, exporting `.txt`, PAGE XML, ALTO v4 XML, and visual overlays.
