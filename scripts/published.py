"""Published BLiMP accuracies (%) used to validate the scoring harness.

Read on 2026-11-17 from the ar5iv HTML versions of the papers (through an automatic page
reader, so check a number against the PDF before quoting it in the report).

Category order follows the papers' 12 columns. The Hugging Face copy of BLiMP has a 13th
`linguistics_term`, "s-selection" (2 paradigms), which the papers count under argument structure.
"""
CATEGORIES = ["anaphor_agreement", "argument_structure", "binding", "control_raising",
              "determiner_noun_agreement", "ellipsis", "filler_gap_dependency", "irregular_forms",
              "island_effects", "npi_licensing", "quantifiers", "subject_verb_agreement"]
MERGE = {"s-selection": "argument_structure"}


def _row(source, overall, values):
    return {"source": source, "overall": overall, "categories": dict(zip(CATEGORIES, values))}


# key: (model name in common.MODELS, score name written by score_blimp.py)
PUBLISHED = {
    ("gpt2m", "ar"): _row(
        "Salazar et al. 2020 (arXiv 1910.14659), Table 7, GPT-2 (345M), <|endoftext|> before and after",
        82.6, [99.4, 83.4, 77.8, 83.0, 96.3, 86.3, 81.3, 94.9, 71.7, 74.7, 74.1, 88.3]),
    ("roberta", "pll_original"): _row(
        "Salazar et al. 2020 (arXiv 1910.14659), Table 7, RoBERTa (base), cased",
        85.4, [97.3, 83.5, 77.8, 81.9, 97.0, 91.4, 90.1, 96.2, 80.7, 81.0, 69.8, 91.9]),
    ("roberta", "pll_word_l2r"): _row(
        "Kauf & Ivanova 2023 (arXiv 2305.10588), Tables 1 and 3, RoBERTa (base), PLL-word-l2r",
        86.7, [97.8, 84.8, 78.7, 84.9, 98.3, 91.6, 90.0, 95.4, 81.0, 84.4, 69.7, 94.0]),
}
