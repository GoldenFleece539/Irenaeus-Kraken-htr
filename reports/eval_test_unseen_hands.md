### Evaluation Report: `test_unseen_hands` (121 lines)

| Metric | Value |
| :--- | ---: |
| **Full Rich-Diplomatic Accuracy (100% - CER NFD)** | **54.93%** |
| **Full Rich-Diplomatic CER (NFD)** | **45.07%** |
| Full Rich-Diplomatic CER (NFC) | 45.11% |
| **Base-Letter-Only Accuracy (24 Greek letters)** | **60.65%** |
| **Base-Letter-Only CER (24 Greek letters)** | **39.35%** |
| Exact Line Match (Full Diplomatic) | 1.65% |
| Exact Line Match (Base Letters) | 2.48% |
| Out-of-Alphabet Predicted Chars (raw) | 0 (100% Greek Leiden compliant) |
| Ground-Truth Chars (NFD / Base) | 3264 / 2793 |

#### Per-Category Leiden & Scribal Mark Breakdown

| Category | GT Count | Pred Count | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| overlines | 31 | 20 | 70.0% | 45.2% | 54.9% |
| underdots | 213 | 21 | 76.2% | 7.5% | 13.7% |
| diaeresis | 5 | 0 | 100.0% | 0.0% | 0.0% |
| lacunae | 181 | 69 | 89.9% | 34.3% | 49.6% |
| illegible_traces | 6 | 7 | 0.0% | 0.0% | 0.0% |
| scribal_punctuation | 35 | 0 | 100.0% | 0.0% | 0.0% |

#### Top Character Substitutions (GT → Pred)

| GT | Pred | Count |
| :---: | :---: | ---: |
| `Θ` | `Δ` | 13 |
| `Ε` | `Σ` | 6 |
| `Π` | `Γ` | 6 |
| `Π` | `Ν` | 6 |
| `Ν` | `Λ` | 5 |
| `Ο` | `Ε` | 5 |
| `Ε` | `Ο` | 5 |
| `Σ` | `Ε` | 5 |
| `Σ` | `Ι` | 5 |
| `Α` | `Ο` | 4 |
| `Ω` | `Ο` | 4 |
| `Μ` | `Ι` | 4 |