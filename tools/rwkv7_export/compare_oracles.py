#!/usr/bin/env python3
"""Validate reference and official RWKV oracle captures."""

import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read oracle {path}: {error}") from error
    for key in ("prompt_token_ids", "generated_token_ids", "events"):
        if key not in value:
            raise ValueError(f"oracle is missing {key}")
    return value


def close_values(reference, official, label, relative, absolute):
    try:
        expected = np.asarray(reference, dtype=np.float64)
        actual = np.asarray(official, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid numeric capture for {label}") from error
    if expected.shape != actual.shape or not np.allclose(
        expected, actual, rtol=relative, atol=absolute
    ):
        difference = float(np.max(np.abs(expected - actual)))
        raise ValueError(
            f"{label} differs by {difference}, tolerance "
            f"rtol={relative} atol={absolute}"
        )


def compare(reference, official, relative=2e-3, absolute=2e-3):
    for key in ("prompt_token_ids", "generated_token_ids"):
        if reference[key] != official[key]:
            raise ValueError(
                f"{key} diverged: {reference[key]!r} != {official[key]!r}"
            )
    if len(reference["events"]) != len(official["events"]):
        raise ValueError("oracle event counts differ")
    for position, (expected, actual) in enumerate(zip(
            reference["events"], official["events"])):
        label = f"event {position}"
        if expected.get("token_id") != actual.get("token_id"):
            raise ValueError(f"{label} processed different token IDs")
        if expected.get("argmax") != actual.get("argmax"):
            raise ValueError(
                f"{label} greedy token diverged: "
                f"{expected.get('argmax')} != {actual.get('argmax')}"
            )
        close_values(
            expected["hidden_values"], actual["hidden_values"],
            f"{label} hidden state", relative, absolute,
        )
        close_values(
            expected["state_matrix_values"], actual["state_matrix_values"],
            f"{label} WKV state", relative, absolute,
        )
        expected_logits = expected["logits"]
        actual_logits = actual["logits"]
        if expected_logits.keys() != actual_logits.keys():
            raise ValueError(f"{label} captured different logits")
        close_values(
            [expected_logits[key] for key in sorted(expected_logits)],
            [actual_logits[key] for key in sorted(actual_logits)],
            f"{label} logits", relative, absolute,
        )
    return len(reference["events"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("official", type=Path)
    parser.add_argument("--rtol", type=float, default=2e-3)
    parser.add_argument("--atol", type=float, default=2e-3)
    args = parser.parse_args()
    try:
        count = compare(
            load(args.reference), load(args.official), args.rtol, args.atol
        )
    except ValueError as error:
        raise SystemExit(f"Oracle comparison failed: {error}") from error
    print(f"Oracle parity passed: {count} events, exact greedy token IDs")


if __name__ == "__main__":
    main()
