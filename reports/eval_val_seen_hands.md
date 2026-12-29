### Evaluation Report: `val_seen_hands` (269 lines)

| Metric | Value |
| :--- | ---: |
| **Full Rich-Diplomatic Accuracy (100% - CER NFD)** | **73.20%** |
| **Full Rich-Diplomatic CER (NFD)** | **26.80%** |
| Full Rich-Diplomatic CER (NFC) | 26.86% |
| **Base-Letter-Only Accuracy (24 Greek letters)** | **76.77%** |
| **Base-Letter-Only CER (24 Greek letters)** | **23.23%** |
| Exact Line Match (Full Diplomatic) | 24.54% |
| Exact Line Match (Base Letters) | 27.14% |
| Out-of-Alphabet Predicted Chars (raw) | 0 (100% Greek Leiden compliant) |
| Ground-Truth Chars (NFD / Base) | 6220 / 5772 |

#### Per-Category Leiden & Scribal Mark Breakdown

| Category | GT Count | Pred Count | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| overlines | 107 | 81 | 87.7% | 66.4% | 75.5% |
| underdots | 188 | 38 | 60.5% | 12.2% | 20.4% |
| diaeresis | 0 | 0 | 100.0% | 100.0% | 100.0% |
| lacunae | 139 | 113 | 61.1% | 49.6% | 54.8% |
| illegible_traces | 2 | 13 | 0.0% | 0.0% | 0.0% |
| scribal_punctuation | 12 | 0 | 100.0% | 0.0% | 0.0% |

#### Top Character Substitutions (GT → Pred)

| GT | Pred | Count |
| :---: | :---: | ---: |
| `Ι` | `Τ` | 5 |
| `Α` | `Λ` | 4 |
| `Γ` | `Τ` | 4 |
| `Τ` | `Ε` | 4 |
| `Λ` | `Ι` | 3 |
| `Τ` | `Π` | 3 |
| `Ο` | `Σ` | 3 |
| `Ν` | `Ο` | 3 |
| `Κ` | `Υ` | 3 |
| `Ε` | `Θ` | 3 |
| `Ε` | `Α` | 3 |
| `Ε` | `Τ` | 3 |