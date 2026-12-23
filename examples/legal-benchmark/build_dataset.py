"""Build the legal benchmark dataset from CUAD v1.

CUAD (Contract Understanding Atticus Dataset) is published by The Atticus
Project under CC BY 4.0. Download ``CUAD_v1.zip`` from
https://zenodo.org/records/4595826, unzip it, then run:

    python build_dataset.py path/to/CUAD_v1.json          # rewrite data/
    python build_dataset.py path/to/CUAD_v1.json --check  # compare with data/

The output is always the same for the same input.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).parent / "data"

PASSAGE_LIMIT = 1200
QUESTIONS_PER_CONTRACT = 5
MIN_LABEL_CHARS = 60
MAX_LABELS = 2

# CUAD title -> the name used in questions and at the top of each passage.
# Picked by hand: different kinds of agreement, all between organizations.
CONTRACTS: dict[str, str] = {
    "2ThemartComInc_19990826_10-12G_EX-10.10_6700288_EX-10.10_Co-Branding Agreement_ Agency Agreement": "Co-Branding and Advertising Agreement between 2TheMart.com and i-Escrow",
    "FUSIONPHARMACEUTICALSINC_06_05_2020-EX-10.17-Supply Agreement - FUSION": "Supply Agreement between the Centre for Probe Development and Commercialization and Fusion Pharmaceuticals",
    "LECLANCHÉ S.A. - JOINT DEVELOPMENT AND MARKETING AGREEMENT": "Joint Development and Marketing Agreement between Oak Ridge Energy Technologies and Leclanché",
    "TodosMedicalLtd_20190328_20-F_EX-4.10_11587157_EX-4.10_Marketing Agreement_ Reseller Agreement": "Marketing and Reseller Agreement between Todos Medical and Care G. B. Plus",
    "AMERICANPHYSICIANSCAPITALINC_03_31_2003-EX-10.26-AGENCY AGREEMENT": "Agency Agreement between Mutual Insurance Corporation of America and Stratton, Cheeseman & Walsh-Nevada",
    "UsioInc_20040428_SB-2_EX-10.11_1723988_EX-10.11_Affiliate Agreement 2": "Affiliate Office Agreement between Payment Data Systems and Network 1 Financial",
    "MphaseTechnologiesInc_20030911_10-K_EX-10.15_1560667_EX-10.15_Co-Branding Agreement": "Co-Branding Agreement between Lucent Technologies and mPhase Technologies",
    "ANIXABIOSCIENCESINC_06_09_2020-EX-10.1-COLLABORATION AGREEMENT": "Collaboration Agreement between Anixa Biosciences and OntoChem",
    "MEDALISTDIVERSIFIEDREIT,INC_05_18_2020-EX-10.1-CONSULTING AGREEMENT": "Consulting Agreement between Medalist Diversified REIT and Gunston Consulting",
    "STWRESOURCESHOLDINGCORP_08_06_2014-EX-10.1-COOPERATION AGREEMENT": "Cooperation Agreement between STW Resources and the City of Fort Stockton",
    "GopageCorp_20140221_10-K_EX-10.1_8432966_EX-10.1_Content License Agreement": "Website Content License Agreement between PSiTech and Empirical Ventures",
    "AlliedEsportsEntertainmentInc_20190815_8-K_EX-10.19_11788293_EX-10.19_Content License Agreement": "Joint Content License Agreement between WPT Enterprises and Zynga",
    "ENTERTAINMENTGAMINGASIAINC_02_15_2005-EX-10.5-DISTRIBUTOR AGREEMENT": "Distributor Agreement between VendingData and Technical Casino Supplies",
    "HfEnterprisesInc_20191223_S-1_EX-10.22_11931299_EX-10.22_Development Agreement": "Outsource Technology Development Agreement between Document Security Systems and HotApp International",
    "SimplicityEsportsGamingCompany_20181130_8-K_EX-10.1_11444071_EX-10.1_Franchise Agreement": "Master Franchise Agreement between I-AM Capital Acquisition Company and Smaaash Entertainment",
    "WEBHELPCOMINC_03_22_2000-EX-10.8-HOSTING AGREEMENT": "Hosting Agreement between eGain Communications and Eliance",
    "KIROMICBIOPHARMA,INC_04_08_2020-EX-10.28-JOINT VENTURE AGREEMENT": "Joint Venture Agreement between Kiromic Biopharma and Molipharma",
    "ArtaraTherapeuticsInc_20200110_8-K_EX-10.5_11943350_EX-10.5_License Agreement": "Sponsored Research and License Agreement between ArTara and the University of Iowa",
    "UAGHINC_04_14_2004-EX-10.18-MAINTENANCE AGREEMENT": "Maintenance Agreement between CityNet Telecommunications and Universal Access",
    "InmodeLtd_20190729_F-1A_EX-10.9_11743243_EX-10.9_Manufacturing Agreement": "Turn-Key Manufacturing Agreement between Flextronics Israel and Invasix",
    "CCAINDUSTRIESINC_04_14_2014-EX-10.1-OUTSOURCING AGREEMENT": "Services Outsourcing Agreement between CCA Industries and Emerson HealthCare",
    "CYBERIANOUTPOSTINC_07_09_1998-EX-10.13-PROMOTION AGREEMENT": "Promotion Agreement between CNET and Cyberian Outpost",
    "SPARKLINGSPRINGWATERHOLDINGSLTD_07_03_2002-EX-10.13-SOFTWARE LICENSE AND MAINTENANCE AGREEMENT": "Software License and Maintenance Agreement between Garman Routing Systems and Sparkling Spring Water",
    "IVILLAGEINC_03_17_1999-EX-10.16-SPONSORSHIP AGREEMENT": "Sponsorship Agreement between iVillage and Ford Motor Media",
    "FTENETWORKS,INC_02_18_2016-EX-99.4-STRATEGIC ALLIANCE AGREEMENT": "Strategic Alliance Agreement between FTE Networks and EDGE Communications Solutions",
}

# CUAD label category -> question.
QUESTIONS: dict[str, str] = {
    "Governing Law": "Which law governs the {name}?",
    "Expiration Date": "When does the initial term of the {name} expire?",
    "Renewal Term": "How can the {name} be renewed or extended after its initial term?",
    "Notice Period To Terminate Renewal": "How much notice stops the {name} from renewing?",
    "Termination For Convenience": "Can a party end the {name} without cause, and how?",
    "Anti-Assignment": "Can a party assign the {name} to someone else, and is consent or notice needed?",
    "Change Of Control": "What happens under the {name} if a party is sold or changes control?",
    "Cap On Liability": "How does the {name} limit a party's liability?",
    "License Grant": "What license does one party grant the other in the {name}?",
    "Ip Ownership Assignment": "Who owns intellectual property created under the {name}?",
    "Audit Rights": "What audit or inspection rights does the {name} give?",
    "Insurance": "What insurance does the {name} require?",
    "Non-Compete": "What restrictions on competing does the {name} contain?",
    "Exclusivity": "What exclusivity commitments does the {name} contain?",
    "No-Solicit Of Employees": "Does the {name} restrict hiring or soliciting the other party's staff?",
    "Minimum Commitment": "What minimum purchase, payment or volume does the {name} require?",
    "Revenue/Profit Sharing": "How are revenue or profits shared under the {name}?",
    "Post-Termination Services": "What must a party still do after the {name} ends?",
    "Warranty Duration": "How long does a warranty last under the {name}?",
    "Liquidated Damages": "What liquidated damages or termination fee does the {name} set?",
}

# Contract -> categories left out after reading every pair by hand. The CUAD
# label is reasonable, but it doesn't answer the question asked here, or the
# filed contract has the key terms blacked out.
REJECTED: dict[str, set[str]] = {
    "Supply Agreement between the Centre for Probe Development and Commercialization and Fusion Pharmaceuticals": {
        "Expiration Date",
        "Insurance",
        "Minimum Commitment",
        "Notice Period To Terminate Renewal",
    },
    "Affiliate Office Agreement between Payment Data Systems and Network 1 Financial": {
        "Governing Law"
    },
    "Consulting Agreement between Medalist Diversified REIT and Gunston Consulting": {
        "Insurance",
        "Revenue/Profit Sharing",
    },
    "Distributor Agreement between VendingData and Technical Casino Supplies": {
        "License Grant"
    },
    "Maintenance Agreement between CityNet Telecommunications and Universal Access": {
        "Anti-Assignment"
    },
    "Turn-Key Manufacturing Agreement between Flextronics Israel and Invasix": {
        "Minimum Commitment"
    },
    "Services Outsourcing Agreement between CCA Industries and Emerson HealthCare": {
        "Revenue/Profit Sharing"
    },
    "Joint Venture Agreement between Kiromic Biopharma and Molipharma": {
        "Expiration Date",
        "License Grant",
    },
    "Promotion Agreement between CNET and Cyberian Outpost": {
        "Minimum Commitment",
        "Revenue/Profit Sharing",
    },
    "Sponsorship Agreement between iVillage and Ford Motor Media": {
        "Warranty Duration"
    },
}

_BREAKS = (
    re.compile(r"\n\s*\n"),  # blank line
    re.compile(r"(?<=[.;:])\s+"),  # end of a sentence or clause
    re.compile(r"\s+"),
)


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _next_cut(text: str, start: int, limit: int) -> int:
    """Return where the passage starting at ``start`` ends."""
    if len(text) - start <= limit:
        return len(text)
    window = text[start : start + limit + 1]
    for pattern in _BREAKS:
        cuts = [m.start() for m in pattern.finditer(window) if m.start() > 0]
        # A tiny passage is a worse result than a less natural cut.
        if cuts and (cuts[-1] >= limit // 3 or pattern is _BREAKS[-1]):
            return start + cuts[-1]
    return start + limit


def split_passages(text: str, limit: int = PASSAGE_LIMIT) -> list[tuple[int, int]]:
    """Split text into ``(start, end)`` ranges of at most ``limit`` characters.

    Cuts at the last blank line that fits, then the last sentence end, then the
    last space. Whitespace between passages is dropped.
    """
    spans: list[tuple[int, int]] = []
    position = 0
    while True:
        while position < len(text) and text[position].isspace():
            position += 1
        if position >= len(text):
            return spans
        end = _next_cut(text, position, limit)
        spans.append((position, position + len(text[position:end].rstrip())))
        position = end


def _label_ranges(qa: dict[str, Any]) -> list[tuple[int, int]]:
    """Return a label's text ranges in reading order, without outer whitespace."""
    ranges = set()
    for answer in qa["answers"]:
        text = answer["text"]
        start = answer["answer_start"] + len(text) - len(text.lstrip())
        ranges.add((start, start + len(text.strip())))
    return sorted(ranges)


def _candidates(
    paragraph: dict[str, Any], passages: list[tuple[int, int]]
) -> dict[str, list[tuple[tuple[int, int], int]]]:
    """Map each usable category to its label ranges and their passage numbers."""
    usable = {}
    for qa in paragraph["qas"]:
        category = qa["id"].rsplit("__", 1)[-1]
        ranges = _label_ranges(qa)
        if category not in QUESTIONS or not 1 <= len(ranges) <= MAX_LABELS:
            continue
        if any(end - start < MIN_LABEL_CHARS for start, end in ranges):
            continue
        placed = [
            (label, number)
            for label in ranges
            for number, (start, end) in enumerate(passages)
            if start <= label[0] and label[1] <= end
        ]
        if len(placed) == len(ranges):
            usable[category] = placed
    return usable


def _choose(
    candidates: dict[str, list[tuple[tuple[int, int], int]]], used: Counter[str]
) -> list[str]:
    """Pick the categories to ask about, least used first.

    A clause that answers several categories is asked about only once.
    """
    chosen: list[str] = []
    taken: list[tuple[int, int]] = []
    order = list(QUESTIONS)
    for category in sorted(candidates, key=lambda c: (used[c], order.index(c))):
        labels = [label for label, _ in candidates[category]]
        overlaps = any(a[0] < b[1] and b[0] < a[1] for a in labels for b in taken)
        if not overlaps and len(chosen) < QUESTIONS_PER_CONTRACT:
            chosen.append(category)
            taken.extend(labels)
    return chosen


def build(
    cuad: dict[str, Any], contracts: dict[str, str] | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the corpus and the questions built from a loaded ``CUAD_v1.json``.

    Raises:
        ValueError: If a chosen contract is not in ``cuad``.
    """
    contracts = CONTRACTS if contracts is None else contracts
    # Accents in CUAD titles can be stored as separate characters.
    paragraphs = {
        unicodedata.normalize("NFC", c["title"]): c["paragraphs"][0]
        for c in cuad["data"]
    }
    missing = [title for title in contracts if title not in paragraphs]
    if missing:
        raise ValueError(f"CUAD file has no contract titled: {', '.join(missing)}")

    corpus: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []
    used: Counter[str] = Counter()
    for index, (title, name) in enumerate(contracts.items(), start=1):
        paragraph = paragraphs[title]
        text = paragraph["context"]
        passages = split_passages(text)
        contents = [f"{name}\n{_collapse(text[s:e])}" for s, e in passages]
        for number, content in enumerate(contents):
            corpus.append(
                {
                    "id": f"c{index:02d}-p{number:03d}",
                    "content": content,
                    "metadata": {"contract": name, "cuad_title": title},
                }
            )

        candidates = {
            category: placed
            for category, placed in _candidates(paragraph, passages).items()
            if category not in REJECTED.get(name, set())
        }
        for category in _choose(candidates, used):
            used[category] += 1
            labels = [_collapse(text[s:e]) for (s, e), _ in candidates[category]]
            gold = sorted({number for _, number in candidates[category]})
            questions.append(
                {
                    "question": QUESTIONS[category].format(name=name),
                    "ground_truth": " ".join(labels),
                    "ground_truth_contexts": [contents[n] for n in gold],
                    "metadata": {
                        "category": category,
                        "contract": name,
                        "passage_ids": [f"c{index:02d}-p{n:03d}" for n in gold],
                        "spans": labels,
                    },
                }
            )
    return corpus, questions


def _dump(items: list[dict[str, Any]]) -> str:
    return json.dumps(items, ensure_ascii=False, indent=1) + "\n"


def main() -> int:
    """Build the dataset, or check that the committed copy is current."""
    parser = argparse.ArgumentParser(description="Build the legal benchmark dataset.")
    parser.add_argument("cuad", type=Path, help="path to CUAD_v1.json")
    parser.add_argument("--check", action="store_true", help="compare, don't write")
    args = parser.parse_args()

    corpus, questions = build(json.loads(args.cuad.read_text(encoding="utf-8")))
    outputs = {"corpus.json": _dump(corpus), "qa.json": _dump(questions)}
    for filename, content in outputs.items():
        path = DATA_DIR / filename
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                print(f"{filename} is out of date")
                return 1
        else:
            path.write_text(content, encoding="utf-8", newline="\n")
    print(f"{len(corpus)} passages, {len(questions)} questions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
