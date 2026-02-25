"""
intelligence/domain_classifier.py
──────────────────────────────────
Classifies a civic query into one of the predefined government service domains.

Domains
───────
passport, education, tax, aadhaar, health, vehicle, land, employment, legal, general

Strategy: weighted keyword matching over the question + extracted keywords.
Returns a DomainResult dataclass with domain name, confidence (0–1) and
the keywords that fired.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set


# ─── Domain → signal keywords (lower-case) ───────────────────────────────────
_DOMAIN_KEYWORDS: Dict[str, List[str]] = {
    "passport": [
        "passport", "visa", "travel document", "tatkal", "ecr", "non-ecr",
        "police verification", "mea", "foreign", "emigration", "pcc",
    ],
    "education": [
        "certificate", "marksheet", "cbse", "board", "10th", "12th", "ssc",
        "hsc", "degree", "migration", "transcript", "university", "school",
        "admit card", "result", "ugc", "aicte", "scholarship", "naac",
    ],
    "tax": [
        "income tax", "gst", "tds", "itr", "return", "pan card", "pan",
        "refund", "tds certificate", "form 16", "form 26as", "advance tax",
        "tax deducted", "efiling", "incometax", "challan",
    ],
    "aadhaar": [
        "aadhaar", "aadhar", "uid", "uidai", "biometric", "enrolment",
        "aadhaar card", "update aadhaar", "link aadhaar", "mobile number",
        "address update", "enrollment id",
    ],
    "health": [
        "ayushman", "abha", "health id", "vaccination", "cowin", "hospital",
        "insurance", "esi", "epfo health", "cghs", "medical certificate",
        "birth certificate", "death certificate",
    ],
    "vehicle": [
        "driving licence", "rc book", "vehicle registration", "transport",
        "rto", "parivahan", "fastag", "challan", "insurance",
        "vehicle", "car", "bike", "two wheeler", "four wheeler",
    ],
    "land": [
        "property", "land", "registry", "mutation", "patta", "khata",
        "encumbrance certificate", "sale deed", "stamp duty", "registration",
        "bhoomi", "land record",
    ],
    "employment": [
        "pf", "provident fund", "epf", "esic", "labour", "employee",
        "gratuity", "uan", "job card", "mgnrega", "nrega", "employment exchange",
        "skill india", "apprentice",
    ],
    "legal": [
        "fir", "police", "court", "affidavit", "legal", "lawyer", "advocate",
        "consumer forum", "rti", "grievance", "complaint", "petition",
        "bail", "high court", "supreme court",
    ],
}

_ALL_DOMAINS = list(_DOMAIN_KEYWORDS.keys()) + ["general"]


@dataclass
class DomainResult:
    domain: str
    confidence: float          # 0.0 – 1.0
    keywords_matched: List[str] = field(default_factory=list)


def classify_domain(question: str, keywords: List[str] | None = None) -> DomainResult:
    """
    Classify the query into a civic domain.

    Parameters
    ----------
    question : Original user question.
    keywords : Pre-extracted keyword list (optional speedup).

    Returns
    -------
    DomainResult with domain, confidence, and matched keywords.
    """
    text = question.lower()
    if keywords:
        text += " " + " ".join(keywords).lower()

    scores: Dict[str, int] = {domain: 0 for domain in _DOMAIN_KEYWORDS}
    matched_per_domain: Dict[str, List[str]] = {d: [] for d in _DOMAIN_KEYWORDS}

    for domain, signals in _DOMAIN_KEYWORDS.items():
        for signal in signals:
            if signal in text:
                scores[domain] += 1
                matched_per_domain[domain].append(signal)

    best_domain = max(scores, key=lambda d: scores[d])
    best_score = scores[best_domain]

    if best_score == 0:
        return DomainResult(domain="general", confidence=0.3, keywords_matched=[])

    total_signals = sum(scores.values())
    confidence = round(min(best_score / max(total_signals, 1) + 0.3, 1.0), 3)

    return DomainResult(
        domain=best_domain,
        confidence=confidence,
        keywords_matched=matched_per_domain[best_domain],
    )
