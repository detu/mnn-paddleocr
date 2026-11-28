#!/usr/bin/env python3
"""Extract PostProcess.character_dict from a PaddleOCR inference.yml into a
plain one-character-per-line dictionary for the C++ recognizer.

usage: export_dict.py inference.yml dict.txt
"""
import sys

import yaml


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 1
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    chars = cfg["PostProcess"]["character_dict"]
    bad = [c for c in chars if "\n" in str(c)]
    if bad:
        raise SystemExit(f"dictionary entries contain newlines: {bad!r}")
    with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as f:
        for c in chars:
            f.write(f"{c}\n")
    print(f"wrote {len(chars)} characters to {sys.argv[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
