"""Fast Levenshtein distance/opcodes via rapidfuzz with pure-Python fallback."""

from __future__ import annotations

try:
    from rapidfuzz.distance import Levenshtein as _RFLev

    def levenshtein_distance(a: str, b: str) -> int:
        return int(_RFLev.distance(a, b))

    def normalized_similarity(a: str, b: str) -> float:
        return float(_RFLev.normalized_similarity(a, b))

    def edit_opcodes(a: str, b: str) -> list[tuple[str, int, int, int, int]]:
        return [(op.tag, op.src_start, op.src_end, op.dest_start, op.dest_end) for op in _RFLev.opcodes(a, b)]

except ImportError:

    def levenshtein_distance(a: str, b: str) -> int:
        if a == b:
            return 0
        la, lb = len(a), len(b)
        if la == 0:
            return lb
        if lb == 0:
            return la
        prev = list(range(lb + 1))
        for i, ca in enumerate(a, start=1):
            curr = [i] + [0] * lb
            for j, cb in enumerate(b, start=1):
                cost = 0 if ca == cb else 1
                curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            prev = curr
        return prev[lb]

    def normalized_similarity(a: str, b: str) -> float:
        max_len = max(len(a), len(b))
        if max_len == 0:
            return 1.0
        return 1.0 - (levenshtein_distance(a, b) / max_len)

    def edit_opcodes(a: str, b: str) -> list[tuple[str, int, int, int, int]]:
        """Exact Levenshtein opcodes: list of (tag, i1, i2, j1, j2)."""
        la, lb = len(a), len(b)
        dp = [[0] * (lb + 1) for _ in range(la + 1)]
        for i in range(la + 1):
            dp[i][0] = i
        for j in range(lb + 1):
            dp[0][j] = j
        for i in range(1, la + 1):
            for j in range(1, lb + 1):
                cost = 0 if a[i - 1] == b[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j - 1] + cost,
                    dp[i - 1][j] + 1,
                    dp[i][j - 1] + 1,
                )

        # Backtrack per-character operations
        raw_ops: list[tuple[str, int, int, int, int]] = []
        i, j = la, lb
        while i > 0 or j > 0:
            if i > 0 and j > 0 and a[i - 1] == b[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
                raw_ops.append(("equal", i - 1, i, j - 1, j))
                i -= 1
                j -= 1
            elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
                raw_ops.append(("replace", i - 1, i, j - 1, j))
                i -= 1
                j -= 1
            elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
                raw_ops.append(("delete", i - 1, i, j, j))
                i -= 1
            else:
                raw_ops.append(("insert", i, i, j - 1, j))
                j -= 1

        raw_ops.reverse()
        if not raw_ops:
            return []

        merged: list[tuple[str, int, int, int, int]] = [raw_ops[0]]
        for tag, i1, i2, j1, j2 in raw_ops[1:]:
            ptag, pi1, pi2, pj1, pj2 = merged[-1]
            if tag == ptag:
                merged[-1] = (ptag, pi1, i2, pj1, j2)
            else:
                merged.append((tag, i1, i2, j1, j2))
        return merged
