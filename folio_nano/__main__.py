"""Classify page text files: python -m folio_nano page1.txt [page2.txt ...]  (one JSON line per file)."""
import json
import sys

from .classifier import FolioNano


def main(paths):
    if not paths:
        sys.exit("usage: python -m folio_nano PAGE.txt [PAGE.txt ...]")
    texts = [open(p, encoding="utf-8").read() for p in paths]
    for path, r in zip(paths, FolioNano().classify(texts)):
        print(json.dumps({"file": path, **{k: r[k] for k in ("form_id", "label", "confidence", "source",
                                                              "jurisdiction")}}))


if __name__ == "__main__":
    main(sys.argv[1:])
