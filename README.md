---
license: other
license_name: polyform-noncommercial-1.0.0
license_link: LICENSE
language:
- en
pipeline_tag: text-classification
library_name: sentence-transformers
base_model: BAAI/bge-small-en-v1.5
datasets:
- open-lumeo/lumeo-taxdoc-bench
tags:
- tax
- tax-documents
- document-classification
- irs
- india
- finance
metrics:
- accuracy
extra_gated_heading: Request access to Folio 1 Nano
extra_gated_prompt: >-
  Folio 1 Nano is free for non-commercial use, including research, under the PolyForm Noncommercial License 1.0.0.
  Commercial use needs a separate written licence from OpenLumeo (arpan@openlumeo.com). Every request is reviewed
  by hand.
extra_gated_fields:
  Full name: text
  Affiliation: text
  Country: country
  Intended use: text
  I will use Folio 1 Nano only for non-commercial purposes under the PolyForm Noncommercial License: checkbox
extra_gated_button_content: Submit request
model-index:
- name: Folio 1 Nano
  results:
  - task:
      type: text-classification
      name: Tax document page classification (form)
    dataset:
      type: open-lumeo/lumeo-taxdoc-bench
      name: LumeoTaxDoc-Bench, held-out test (616 labelled pages)
      config: benchmark
      split: test
    metrics:
    - type: accuracy
      value: 0.961
  - task:
      type: text-classification
      name: Tax document page classification (form)
    dataset:
      type: open-lumeo/lumeo-taxdoc-bench
      name: LumeoTaxDoc-Bench, frozen confirmation set (308 labelled pages)
      config: confirmation
      split: test
    metrics:
    - type: accuracy
      value: 0.9058
---

# Folio 1 Nano

**OpenLumeo Folio 1 Nano** classifies pages of US and Indian tax documents from their text. For each page it returns
which form the page is (one of 263 forms, or "not in the form list"), the jurisdiction that issued it, and, when you
supply the taxpayer's and spouse's names, whose document it is. It runs on a laptop CPU with no API calls.

It is the free local stage of the tiered classifier described in the paper
[Beyond the Form Number: A Cost-Aware Tiered Classifier and Benchmark for US and Indian Tax Documents](https://www.researchgate.net/publication/418656672_Beyond_the_Form_Number_A_Cost-Aware_Tiered_Classifier_and_Benchmark_for_US_and_Indian_Tax_Documents)
(Arpan Mondal, OpenLumeo, 2026), packaged to run on its own.

| | |
|---|---|
| Input | Text of one page (PDF text layer or OCR) |
| Output | Form id, form name, confidence, jurisdiction, owner (when names are given) |
| Forms | 260 IRS forms plus Indian Form 16, 26AS and AIS; `not_in_this_list` for anything else |
| Size | 33M-parameter sentence encoder (BAAI/bge-small-en-v1.5, downloaded at first use) plus an 813 KB head |
| Speed | 23 ms median, 75 ms p95 per page on an Apple M3 Pro CPU, after loading |
| Licence | PolyForm Noncommercial 1.0.0; commercial use by written permission |

## How it works

1. **Identifier rules.** The printed form identifier is read from the page's header and footer. It is accepted only
   when it is unambiguous and corroborated: an OMB number registered to that form, or the header and footer naming
   the same form. Indian forms carry no OMB number and are accepted on one identifier.
2. **Local model.** If the rules do not accept, the page's first 25 and last 10 lines are embedded with
   bge-small-en-v1.5 and a linear softmax head picks one of the 264 labels.
3. **Jurisdiction and owner.** Jurisdiction comes from the predicted form's registry entry (or a US state named on
   a not-in-list page). Owner is `taxpayer`, `spouse`, `joint` or `unknown`, from which supplied names the page prints.

Every page gets an answer and a confidence (1.0 for an accepted identifier). Folio does not decide when to hand a page
to a person or a larger model: pick a confidence threshold for your own use. The coverage figures below help.

## Quick start

The code is on [GitHub](https://github.com/openlumeo/folio-1-nano) and here. The weights (`model.safetensors`) are
only on Hugging Face, behind the access form at the top of
[huggingface.co/open-lumeo/folio-1-nano](https://huggingface.co/open-lumeo/folio-1-nano). Once your request is
approved, log in with a Hugging Face token and download the repository:

```bash
pip install -r requirements.txt huggingface_hub
hf auth login
hf download open-lumeo/folio-1-nano --local-dir folio-1-nano
cd folio-1-nano
```

```python
from folio_nano import FolioNano

folio = FolioNano(".")  # path to this repository
page = open("page.txt").read()
r = folio.classify(page, household={"taxpayer": ["Jane", "Doe"], "spouse": ["John", "Doe"]})
print(r["form_id"], r["label"], r["confidence"], r["jurisdiction"], r["owner"])
```

Command line, one JSON line per page:

```bash
python -m folio_nano page1.txt page2.txt
```

The weights are plain arrays in `model.safetensors`; no pickle is loaded. The sentence encoder downloads from
BAAI's Hugging Face repository at first use.

## Results

All numbers come from logged runs with the LumeoTaxDoc-Bench scorers, with document-level bootstrap 95% confidence
intervals (2,000 resamples).

**Held-out test split, 616 labelled pages**

| System | Accuracy | 95% CI | Cost per page |
|---|---:|---|---:|
| **Folio 1 Nano** | **96.1%** | 94.6 to 97.7 | $0 |
| Claude Opus 5.5 (paper) | 97.1% | 95.9 to 98.3 | $0.00713 |
| Tiered classifier P1 (paper) | 95.0% | 92.9 to 96.8 | $0.0000039 |
| Local model alone (paper) | 95.6% | 94.0 to 97.2 | $0 |

By tier: clean 100%, identifiers masked 100%, Indian cross-border 100%, open set 98.4%, substitute layouts 95.3%,
degraded scans 88.8%, form-revision split 88.8%. The identifier rules settled 34% of pages, all correctly (209 of 209).

Confidence ranks errors well: keeping the 95% of pages with the highest confidence gives 99.1% accuracy (580 of 585), and the top
90% gives 99.5% (AURC 0.0022, expected calibration error 0.016).

**Frozen confirmation set of unseen material, 308 labelled pages**

| System | Accuracy | 95% CI |
|---|---:|---|
| **Folio 1 Nano** | **90.6%** | 84.6 to 95.1 |
| Claude Opus 5.5 (paper) | 98.1% | 96.4 to 99.4 |
| Local model alone (paper) | 82.5% | 75.0 to 88.1 |

By part: TY2024 W-2s and 1099-Rs on official forms 100%, unseen invoice templates 100%, new synthetic layouts 90.0%,
**blank returns from seven states not seen in training 30.8% (8 of 26)**.

**How these numbers should be read.** The paper's operating points were fixed and committed before the test split
was run. Folio 1 Nano's configuration (identifier rules followed by the local model, page by page, with no escalation)
was assembled in December 2026, after the test and confirmation results were known. Its components were not changed
or re-fitted: the head is the one trained on 1 October 2026, and the packaged weights reproduce the logged
local-model predictions on all 555 test pages that used it and all 365 confirmation pages. Still, treat the results
above as post-hoc, not pre-registered.

## Limitations

- **Unfamiliar layouts.** Accuracy drops on layouts unlike the training data. Blank state returns from unseen states
  are mostly labelled Form 1040 or W-2 with high confidence. Route state documents to review.
- **Owner** is the least accurate label for every system in the paper. Folio only matches names you supply; it cannot
  see who a document belongs to from intake context. Confirm owner labels before using them.
- **Text only.** Scanned pages need OCR first; degraded OCR lowers accuracy (88.8% on the degraded tier).
- **Fixed form list.** Forms outside the 263 should come back as `not_in_this_list`, but a page that resembles a
  listed form may be labelled as that form.
- **Tax-year revisions.** Trained on TY2025 forms; 88.8% on pages whose form revision differs from the training one.
- **No real taxpayer documents** were used for training or testing. Indian results rest on synthetic pages.
- Not tax advice, and not a substitute for review by a qualified preparer.

## Training data

The head was fitted on the LumeoTaxDoc-Bench train split (1,062 pages: TaxCalcBench-derived returns, FATURA
invoices, blank IRS and state forms, and OpenLumeo synthetic Indian and statement pages) plus text renders of the
registry's IRS form PDFs, and its temperature was fitted on the dev split. No test or confirmation page was used.
Sources and licences are in `NOTICE`.

## Licence and commercial use

Folio 1 Nano is released under the [PolyForm Noncommercial License 1.0.0](LICENSE). Research, teaching, personal
study and use by non-commercial organisations are permitted. **Any commercial use, including inside a paid product or
service or for a company's internal operations, needs a separate written licence.** Contact arpan@openlumeo.com.

Access requests on this page are reviewed by hand.

## Citation

```bibtex
@misc{mondal2026beyond,
  title        = {Beyond the Form Number: A Cost-Aware Tiered Classifier and Benchmark for {US} and {Indian} Tax Documents},
  author       = {Mondal, Arpan},
  year         = {2026},
  organization = {OpenLumeo},
  howpublished = {\url{https://www.researchgate.net/publication/418656672_Beyond_the_Form_Number_A_Cost-Aware_Tiered_Classifier_and_Benchmark_for_US_and_Indian_Tax_Documents}}
}
```

Benchmark: [github.com/openlumeo/lumeo-taxdoc-bench](https://github.com/openlumeo/lumeo-taxdoc-bench) ·
[huggingface.co/datasets/open-lumeo/lumeo-taxdoc-bench](https://huggingface.co/datasets/open-lumeo/lumeo-taxdoc-bench)

Contact: arpan@openlumeo.com
