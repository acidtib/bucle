#!/usr/bin/env python3
"""Measure logit quality between a reference dump and a candidate dump.

Both dumps are contiguous little-endian F32 rows of `--vocab` values, as written
by `bucle logits MODEL --binary --tokens ...`. The script reports mean and
maximum KL divergence KL(softmax(reference) || softmax(candidate)) in nats,
top-1 agreement, mean top-5 overlap, and the maximum relative L2 per row
(||candidate - reference|| / max(||reference||, 1e-12)). Rows are processed in
blocks so a dump of several GB does not need to fit in memory.

This is the measurement for issue #29, the decision on 8-bit prefill activations.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


TOP = 5
BLOCK_ROWS = 32


@dataclass(frozen=True)
class Metrics:
    start_row: int
    end_row: int
    mean_kl: float
    max_kl: float
    top1_agreement: float
    top5_overlap: float
    max_relative_l2: float

    @property
    def rows(self):
        return self.end_row - self.start_row


def read_dump(path, vocab):
    """Map a binary logit dump as a (rows, vocab) array."""
    if vocab <= 0:
        raise ValueError("--vocab must be positive")
    size = path.stat().st_size
    rows, remainder = divmod(size, vocab * 4)
    if remainder:
        raise ValueError(
            f"{path}: {size} bytes is not a whole number of {vocab}-value FP32 rows")
    if rows == 0:
        raise ValueError(f"{path}: dump has no rows")
    return np.memmap(path, dtype="<f4", mode="r", shape=(rows, vocab))


def parse_rows(text, rows):
    """Parse a START:END row range, with END exclusive."""
    parts = text.split(":")
    if len(parts) != 2:
        raise ValueError(f"--rows must be START:END, got {text!r}")
    try:
        start, end = (int(part) for part in parts)
    except ValueError:
        raise ValueError(f"--rows must be START:END with integers, got {text!r}") from None
    if not 0 <= start < end <= rows:
        raise ValueError(f"--rows {text}: need 0 <= START < END <= {rows}")
    return start, end


def log_softmax_rows(logits):
    """Log-softmax each float64 row after subtracting its maximum."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def measure(reference, candidate, start=0, end=None, block_rows=BLOCK_ROWS):
    """Compare all selected rows of two (rows, vocab) logit arrays."""
    if reference.shape[0] != candidate.shape[0]:
        raise ValueError(
            f"row counts differ: {reference.shape[0]} != {candidate.shape[0]}")
    if reference.shape[1] != candidate.shape[1]:
        raise ValueError(
            f"row widths differ: {reference.shape[1]} != {candidate.shape[1]}")
    if reference.shape[1] < TOP:
        raise ValueError(f"row width {reference.shape[1]} is too small for top-{TOP} overlap")
    end = reference.shape[0] if end is None else end
    if not 0 <= start < end <= reference.shape[0]:
        raise ValueError(f"row range {start}:{end} is outside 0:{reference.shape[0]}")

    total_kl = 0.0
    max_kl = 0.0
    top1_matches = 0
    total_overlap = 0.0
    max_relative_l2 = 0.0
    for begin in range(start, end, block_rows):
        stop = min(begin + block_rows, end)
        left = np.asarray(reference[begin:stop], dtype=np.float64)
        right = np.asarray(candidate[begin:stop], dtype=np.float64)
        finite = np.isfinite(left).all(axis=1) & np.isfinite(right).all(axis=1)
        if not finite.all():
            row = begin + int(np.flatnonzero(~finite)[0])
            raise ValueError(f"non-finite logits at row {row}")

        left_log = log_softmax_rows(left)
        right_log = log_softmax_rows(right)
        kl = np.exp(left_log) * (left_log - right_log)
        kl = kl.sum(axis=1)
        # Rounding can make a KL that should be zero slightly negative.
        np.maximum(kl, 0.0, out=kl)

        reference_top = np.argpartition(left, -TOP, axis=1)[:, -TOP:]
        candidate_top = np.argpartition(right, -TOP, axis=1)[:, -TOP:]
        overlap = np.any(reference_top[:, :, None] == candidate_top[:, None, :], axis=2)
        relative_l2 = (np.linalg.norm(left - right, axis=1)
                       / np.maximum(np.linalg.norm(left, axis=1), 1e-12))

        total_kl += float(kl.sum())
        max_kl = max(max_kl, float(kl.max()))
        top1_matches += int(np.count_nonzero(left.argmax(axis=1) == right.argmax(axis=1)))
        total_overlap += float(overlap.sum(axis=1).sum())
        max_relative_l2 = max(max_relative_l2, float(relative_l2.max()))

    rows = end - start
    return Metrics(start, end, total_kl / rows, max_kl, top1_matches / rows,
                   total_overlap / rows, max_relative_l2)


def write_json(path, metrics):
    data = {
        "rows": metrics.rows,
        "start_row": metrics.start_row,
        "end_row": metrics.end_row,
        "mean_kl_nats": metrics.mean_kl,
        "max_kl_nats": metrics.max_kl,
        "top1_agreement_percent": 100 * metrics.top1_agreement,
        "mean_top5_overlap": metrics.top5_overlap,
        "max_relative_l2": metrics.max_relative_l2,
    }
    path.write_text(json.dumps(data, indent=2) + "\n")


def print_table(metrics):
    print("| Metric | Value |")
    print("|---|---:|")
    print(f"| Rows | {metrics.rows} |")
    print(f"| Mean KL (nats) | {metrics.mean_kl:.6g} |")
    print(f"| Max KL (nats) | {metrics.max_kl:.6g} |")
    print(f"| Top-1 agreement | {100 * metrics.top1_agreement:.2f}% |")
    print(f"| Mean top-5 overlap | {metrics.top5_overlap:.3f} / {TOP} |")
    print(f"| Max relative L2 | {metrics.max_relative_l2:.8g} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Reference logit dump.")
    parser.add_argument("candidate", type=Path, help="Candidate logit dump.")
    parser.add_argument("--vocab", type=int, required=True,
                        help="Row width in values, the model vocabulary size.")
    parser.add_argument("--rows", help="Limit to rows START:END (END exclusive).")
    parser.add_argument("--json", type=Path, help="Also write the numbers as JSON.")
    args = parser.parse_args()

    try:
        reference = read_dump(args.reference, args.vocab)
        candidate = read_dump(args.candidate, args.vocab)
        if reference.shape[0] != candidate.shape[0]:
            raise ValueError(
                f"row counts differ: {args.reference} has {reference.shape[0]}, "
                f"{args.candidate} has {candidate.shape[0]}")
        start, end = (0, reference.shape[0])
        if args.rows is not None:
            start, end = parse_rows(args.rows, reference.shape[0])
        metrics = measure(reference, candidate, start, end)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print_table(metrics)
    if args.json is not None:
        write_json(args.json, metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
