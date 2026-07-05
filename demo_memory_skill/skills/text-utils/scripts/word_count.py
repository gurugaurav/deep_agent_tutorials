#!/usr/bin/env python3
"""
word_count.py — deterministic line/word/character counter.

Usage:
    python word_count.py <path>

Prints three integers separated by spaces: lines words characters
"""
import sys


def main():
    if len(sys.argv) != 2:
        print("usage: word_count.py <path>", file=sys.stderr)
        sys.exit(1)

    path = sys.argv[1]
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
    except OSError as e:
        print(f"error: could not read {path}: {e}", file=sys.stderr)
        sys.exit(1)

    lines = text.splitlines()
    words = text.split()
    print(f"lines={len(lines)} words={len(words)} characters={len(text)}")


if __name__ == "__main__":
    main()
