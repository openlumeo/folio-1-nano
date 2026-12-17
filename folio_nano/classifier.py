"""Folio 1 Nano: page-level classifier for US and Indian tax documents.

Pipeline for one page of text (layout text or OCR):
  1. Identifier rules: read the printed form identifier in the page's header and footer bands and accept it only
     when it is unambiguous and corroborated (an OMB number registered to that form, or header and footer naming the
     same form; Indian forms carry no OMB number and accept on one identifier).
  2. Local model: if the rules do not accept, a sentence embedding of the page's first 25 and last 10 lines goes
     through a linear softmax head over 263 forms plus "not_in_this_list".
  3. Heads: jurisdiction from the registry entry of the predicted form (or a US state named on a not-in-list page);
     owner from taxpayer and spouse names when the caller supplies them.

Every page gets an answer and a confidence. Choosing a confidence below which a page goes to a person or a larger
model is left to the user; see the model card for accuracy at fixed coverage.
"""
import json
import os
import re

import numpy as np

NOT_IN_LIST = "not_in_this_list"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STATES = {"CA": r"California|Franchise Tax Board|\bFTB\b", "IL": r"Illinois Department of Revenue|\bIL-1040\b",
          "NY": r"New York State|Department of Taxation and Finance|\bIT-201\b", "VA": r"Virginia|\bForm 760\b"}
OMB = re.compile(r"OMB\s*No\.?\s*(\d{4})\s*-\s*(\d{4})", re.I)


# ---------------------------------------------------------------- identifier rules

def _bands(text, band):
    lines = [l for l in text.splitlines() if l.strip()]
    k = max(2, round(len(lines) * band))
    return lines[:k], (lines[-k:] if len(lines) > k else [])


def _ids_in_lines(pats, lines, order):
    best = {}
    for i, line in enumerate(lines):
        for rx, fid in pats:
            for m in rx.finditer(line):
                k = (i, m.start())
                if k not in best or (m.end() - m.start()) > (best[k][2] - best[k][1]):
                    best[k] = (i, m.start(), m.end(), fid)
    hits = sorted(best.values())
    if not hits:
        return None
    return (hits[-1] if order == "bottom" else hits[0])[3]


class IdentifierRules:
    def __init__(self, registry, band=0.15):
        self.reg, self.band = registry, band
        self.pats = [(re.compile(a, re.I if fid.startswith("in-") else 0), fid)
                     for fid, e in registry["entries"].items() for a in e["aliases"]]

    def __call__(self, text):
        head, foot = _bands(text, self.band)
        footer_id = _ids_in_lines(self.pats, foot, "bottom")
        header_id = _ids_in_lines(self.pats, head, "top")
        ombs = {f"{a}-{b}" for a, b in OMB.findall(text)}
        omb_forms = {f for o in ombs for f in self.reg["omb_index"].get(o, [])}
        cand = footer_id or header_id
        if not cand:
            return None, "no identifier in header or footer"
        if footer_id and header_id and footer_id != header_id:
            return None, f"header {header_id} vs footer {footer_id}"
        if ombs and cand not in omb_forms:
            return None, f"{cand} not registered under the printed OMB number"
        if self.reg["entries"][cand]["omb"] and not ombs and not (footer_id and header_id):
            return None, f"{cand} not corroborated"
        return cand, "accepted"


# ---------------------------------------------------------------- local model

def model_input(text, head_lines=25, tail_lines=10, max_chars=4000):
    lines = [re.sub(r"\s+", " ", l).strip() for l in text.splitlines() if l.strip()]
    n = head_lines + tail_lines
    keep = lines[:head_lines] + (lines[-tail_lines:] if len(lines) > n else lines[head_lines:])
    return "\n".join(keep)[:max_chars]


class LocalModel:
    def __init__(self, path=HERE, device="cpu"):
        from safetensors.numpy import load_file
        from sentence_transformers import SentenceTransformer
        self.cfg = json.load(open(os.path.join(path, "config.json")))
        w = load_file(os.path.join(path, "model.safetensors"))
        self.W, self.b = w["head.weight"], w["head.bias"]
        self.classes = self.cfg["head"]["classes"]
        self.T = self.cfg["head"]["temperature"]
        e = self.cfg["embedder"]
        self.e = e
        self.encoder = SentenceTransformer(e["model"], revision=e["revision"], device=device)

    def __call__(self, texts, top=3):
        e = self.e
        X = self.encoder.encode([model_input(t, e["head_lines"], e["tail_lines"], e["max_chars"]) for t in texts],
                                batch_size=32, normalize_embeddings=e["normalize"], show_progress_bar=False)
        z = (X @ self.W.T + self.b) / self.T
        z = z - z.max(1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        out = []
        for row in p:
            o = np.argsort(-row)[:top]
            out.append([(self.classes[i], float(row[i])) for i in o])
        return out


# ---------------------------------------------------------------- heads

def jurisdiction(form_id, text, registry):
    if form_id in registry["entries"]:
        return registry["entries"][form_id]["jurisdiction"]
    for st, rx in STATES.items():
        if re.search(rx, text):
            return f"US-{st}"
    return "none"


def owner(text, household):
    """household: {"taxpayer": ["First", "Last"], "spouse": ["First", "Last"]} or None."""
    if not household:
        return "unknown"

    def has(name):
        return bool(name) and all(re.search(rf"\b{re.escape(p)}\b", text, re.I) for p in name)
    a, b = has(household.get("taxpayer")), has(household.get("spouse"))
    return "joint" if a and b else "taxpayer" if a else "spouse" if b else "unknown"


# ---------------------------------------------------------------- public API

class FolioNano:
    def __init__(self, path=HERE, device="cpu"):
        self.registry = json.load(open(os.path.join(path, "registry.json")))
        self.model = LocalModel(path, device)
        self.rules = IdentifierRules(self.registry, self.model.cfg["rules"]["band"])

    def classify(self, pages, household=None):
        """pages: a page text or a list of page texts. Returns one dict per page."""
        single = isinstance(pages, str)
        pages = [pages] if single else list(pages)
        out = [None] * len(pages)
        todo = []
        for i, text in enumerate(pages):
            fid, why = self.rules(text)
            if fid:
                out[i] = {"form_id": fid, "confidence": 1.0, "source": "identifier", "top": [(fid, 1.0)]}
            else:
                todo.append(i)
        if todo:
            for i, top in zip(todo, self.model([pages[i] for i in todo])):
                out[i] = {"form_id": top[0][0], "confidence": top[0][1], "source": "model", "top": top}
        for i, text in enumerate(pages):
            fid = out[i]["form_id"]
            e = self.registry["entries"].get(fid)
            out[i].update({"label": e["label"] if e else "Not in the form list",
                           "jurisdiction": jurisdiction(fid, text, self.registry),
                           "owner": owner(text, household)})
        return out[0] if single else out
