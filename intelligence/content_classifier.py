"""
intelligence/content_classifier.py
────────────────────────────────────
Classifies civic content into three categories:
  - **"information"** : factual, helpful, how-to, official
  - **"opinion"**     : personal views, reviews, recommendations, experiences
  - **"problem"**     : complaint, issue, frustration, grievance

Problem sub-categories:
  - complaint   : user expressing dissatisfaction with a service
  - issue       : technical or process failure (site down, error, bug)
  - grievance   : corruption, harassment, malpractice
  - help_needed : user asking for help with an ongoing problem

Uses fast keyword/pattern matching — no external API calls.
Includes language detection using langdetect.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

# ═══════════════════════════════════════════════════════════════════════════════
# LANGUAGE DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

_LANG_NAMES: Dict[str, str] = {
    "en": "English", "hi": "Hindi", "ta": "Tamil", "te": "Telugu",
    "bn": "Bengali", "mr": "Marathi", "gu": "Gujarati", "kn": "Kannada",
    "ml": "Malayalam", "pa": "Punjabi", "ur": "Urdu", "or": "Odia",
    "as": "Assamese", "ne": "Nepali", "si": "Sinhala",
    "ar": "Arabic", "fr": "French", "de": "German", "es": "Spanish",
    "pt": "Portuguese", "ja": "Japanese", "ko": "Korean", "zh-cn": "Chinese",
    "ru": "Russian", "it": "Italian", "nl": "Dutch", "tr": "Turkish",
    "th": "Thai", "vi": "Vietnamese", "id": "Indonesian", "ms": "Malay",
}


def detect_language(text: str) -> Dict[str, str]:
    """Detect the language of a text string using Unicode script analysis.

    Uses character-range checks instead of langdetect to avoid
    false positives on short English text.  Only flags non-English
    when ≥15 % of alphabetic characters belong to a non-Latin script.

    Returns
    -------
    dict
        ``{"lang_code": "en", "lang_name": "English"}``
    """
    _DEFAULT = {"lang_code": "en", "lang_name": "English"}
    if not text or len(text.strip()) < 5:
        return _DEFAULT

    # Unicode ranges → (lang_code, lang_name)
    _SCRIPTS = [
        ('\u0900', '\u097F', 'hi', 'Hindi'),        # Devanagari
        ('\u0B80', '\u0BFF', 'ta', 'Tamil'),
        ('\u0C00', '\u0C7F', 'te', 'Telugu'),
        ('\u0980', '\u09FF', 'bn', 'Bengali'),
        ('\u0A80', '\u0AFF', 'gu', 'Gujarati'),
        ('\u0C80', '\u0CFF', 'kn', 'Kannada'),
        ('\u0D00', '\u0D7F', 'ml', 'Malayalam'),
        ('\u0A00', '\u0A7F', 'pa', 'Punjabi'),
        ('\u0600', '\u06FF', 'ar', 'Arabic/Urdu'),
        ('\u0E00', '\u0E7F', 'th', 'Thai'),
        ('\u4E00', '\u9FFF', 'zh', 'Chinese'),
        ('\u3040', '\u309F', 'ja', 'Japanese'),
        ('\uAC00', '\uD7AF', 'ko', 'Korean'),
        ('\u0400', '\u04FF', 'ru', 'Russian'),
        ('\u0B00', '\u0B7F', 'or', 'Odia'),
    ]

    alpha_count = 0
    script_counts: Dict[str, int] = {}
    script_map: Dict[str, str] = {}

    for ch in text:
        if not ch.isalpha():
            continue
        alpha_count += 1
        for lo, hi, code, name in _SCRIPTS:
            if lo <= ch <= hi:
                script_counts[code] = script_counts.get(code, 0) + 1
                script_map[code] = name
                break

    if alpha_count == 0:
        return _DEFAULT

    # Need ≥15% of alphabetic chars in a non-Latin script
    for code, count in sorted(script_counts.items(), key=lambda x: -x[1]):
        if count / alpha_count >= 0.15:
            return {"lang_code": code, "lang_name": script_map[code]}

    return _DEFAULT


# ═══════════════════════════════════════════════════════════════════════════════
# PROBLEM DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

_PROBLEM_PHRASES: List[str] = [
    # ── Service not working ──
    "not working", "doesn't work", "does not work", "didn't work",
    "not functioning", "stopped working", "not opening",
    "not responding", "no response", "no reply", "no update",
    # ── Status / delivery issues ──
    "not received", "not updated", "not reflected", "not showing",
    "not accepted", "not approved", "not processed", "not delivered",
    "not getting", "not able", "can not", "could not",
    # ── Infrastructure down ──
    "server down", "site down", "website down", "portal down",
    "page not found", "link broken", "link not working",
    # ── OTP / payment / login ──
    "otp not received", "otp not coming", "otp issue", "otp expired",
    "payment failed", "transaction failed", "login failed", "login error",
    "verification failed", "authentication failed",
    # ── Application status ──
    "application rejected", "form rejected", "request denied",
    "application stuck", "application pending",
    "still waiting", "still pending", "no status update",
    # ── Time / delay ──
    "long wait", "too long", "too slow", "very slow",
    "been waiting", "days waiting", "months waiting", "weeks waiting",
    "how long does it take", "when will i get",
    "not yet received", "not yet updated", "not yet processed",
    # ── Helplessness ──
    "no one is helping", "nobody is helping", "no help",
    "waste of time", "wasted time", "time waste",
    "running around", "run around", "going in circles",
    "sent from one place to another", "sent pillar to post",
    "passed the buck", "no accountability",
    # ── Corruption / bribery ──
    "asking for bribe", "asked for bribe", "demanded money",
    "under the table", "under table payment",
    # ── Bad experience ──
    "very bad", "very poor", "worst experience", "bad experience",
    "poor service", "terrible service", "pathetic service",
    "rude staff", "rude behavior", "rude behaviour", "misbehaved",
    "treated badly", "no proper", "improper",
    # ── Help seeking ──
    "help me", "please help", "need help", "urgent help",
    "what to do", "what should i do", "what can i do",
    "how to fix", "how to solve", "how to resolve",
    # ── Specific issues ──
    "facing issue", "facing problem", "having issue", "having problem",
    "anyone else facing", "same issue", "same problem",
    "extra charge", "hidden charge", "overcharged", "double charged",
    "money deducted", "amount deducted", "refund not received",
    "no refund", "where is my refund", "refund pending",
    "wrong name", "wrong address", "wrong details", "wrong information",
    "name mismatch", "date mismatch", "data mismatch",
    "spelling mistake", "incorrect details",
    "card not received", "document not received",
    # ── Strong negatives ──
    "completely useless", "absolute waste", "total waste",
    "utter failure", "complete failure", "never works",
    "always crashes", "keeps crashing", "keeps failing",
    "no solution", "no resolution", "unresolved",
    "fed up", "sick and tired", "had enough",
    # ── Hindi problem phrases ──
    "kaam nahi kar raha", "kaam nahi ho raha", "nahi mil raha",
    "nahi aa raha", "abhi tak nahi", "koi jawab nahi",
    "bahut bura", "bahut kharab", "ghoos maang rahe",
    "rishwat", "pareshaan", "pareshan", "problem hai",
    "dikkat hai", "issue hai",
]

_PROBLEM_WORDS = {
    "complaint", "complaints", "grievance", "grievances",
    "issue", "issues", "problem", "problems", "trouble", "troubles",
    "error", "errors", "bug", "bugs", "glitch", "crash", "crashed",
    "failed", "fails", "failure", "broken", "fault", "faulty",
    "rejected", "rejection", "denied", "declined", "refused",
    "cancelled", "canceled", "revoked", "suspended",
    "delayed", "delay", "pending", "stuck", "stalled", "backlog",
    "overdue", "expired",
    "frustrated", "frustrating", "frustration", "angry", "furious",
    "annoyed", "disappointed", "disappointing", "disgusted",
    "terrible", "horrible", "worst", "pathetic", "useless",
    "hopeless", "helpless", "nightmare", "disaster",
    "scam", "fraud", "fake", "corrupt", "corruption",
    "bribe", "bribery", "extortion", "illegal", "harassed", "harassment",
    "cheated", "cheating", "malpractice", "negligence",
    "lost", "missing", "stolen", "misplaced",
    "unavailable", "inaccessible", "unreachable", "unresponsive",
    "offline", "outage", "downtime",
    "slow", "laggy", "hanging",
    "urgent", "emergency", "critical", "severe",
    # extra
    "deadlock", "freeze", "frozen", "timeout", "timed out",
    "malfunction", "malfunctioning", "defective",
    "inconvenience", "inconvenient", "unacceptable",
    "substandard", "shoddy", "shabby", "deplorable",
    "outrageous", "appalling", "atrocious", "abysmal",
}

_PROBLEM_PATTERNS = [
    re.compile(r"\bnot\s+(working|updating|showing|received|receiving|reflecting|responding|loading|opening|accepting|connecting|processing|available|possible|accessible|functional|resolved|fixed|done)\b", re.I),
    re.compile(r"\b(unable|cannot|can'?t|couldn'?t|won'?t|don'?t)\s+(?:to\s+)?\w+", re.I),
    re.compile(r"\bstill\s+(waiting|pending|not|no|stuck|unresolved|broken|down)\b", re.I),
    re.compile(r"\b(why|when)\s+(is|will|has|hasn'?t|isn'?t|won'?t)\s+(it|my|the|this)\b", re.I),
    re.compile(r"\b(no\s*one|nobody)\s+(is|has|will|cares|responds|helps|replies|answers)\b", re.I),
    re.compile(r"@\w+\s*(please|help|fix|resolve|check|look\s+into|respond|reply|update|where)", re.I),
    re.compile(r"\b(since|from|for)\s+(last\s+)?\d+\s*(days?|weeks?|months?|hours?|years?)\b", re.I),
    re.compile(r"[!?]{2,}"),
    re.compile(r"\b[A-Z]{4,}\b.*\b[A-Z]{4,}\b"),
    re.compile(r"\b(worst|bad|terrible|pathetic|poor|horrible|useless|hopeless)\s+(service|experience|portal|website|system|process|staff|department|office|app|application|response)\b", re.I),
    re.compile(r"\d+\s*(days?|months?|weeks?)\s*(and|but|still)\s*(no|not|nothing|zero)\b", re.I),
    re.compile(r"\b(need|want|demand|expecting)\s+(a\s+)?(resolution|refund|fix|solution|action|response|reply|update|answer|callback)\b", re.I),
    re.compile(r"\b(please|kindly)\s+(do\s+something|take\s+action|resolve|fix|help|look\s+into|check|respond|escalate|intervene)\b", re.I),
    re.compile(r"\bi\s+(am|have\s+been|'ve\s+been)\s+(facing|having|experiencing|suffering|dealing\s+with)\b", re.I),
    # Sentiment amplifiers
    re.compile(r"\b(very|extremely|highly|absolutely|totally|completely|utterly)\s+(frustrated|disappointed|angry|annoyed|bad|poor|slow|useless)\b", re.I),
    # Asking for accountability
    re.compile(r"\bwho\s+(is|will\s+be)\s+(responsible|accountable|answerable)\b", re.I),
    re.compile(r"\bfile\s+(a\s+)?(complaint|grievance|case|FIR|RTI)\b", re.I),
]

# ═══════════════════════════════════════════════════════════════════════════════
# OPINION DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

_OPINION_PHRASES: List[str] = [
    # ── Personal views ──
    "in my opinion", "i think", "i feel", "i believe", "i suggest",
    "my experience", "my view", "my take", "from my experience",
    "personally i", "in my experience", "according to me",
    # ── Recommendations ──
    "i would recommend", "i recommend", "i would suggest",
    "it would be better", "it should be", "they should",
    "i found it", "i found that", "i noticed",
    # ── Perspective phrases ──
    "based on my", "from what i", "as far as i know",
    "people should", "everyone should", "citizens should",
    "the government should", "they need to", "authorities should",
    # ── Comparisons ──
    "better than", "worse than", "compared to",
    "more efficient than", "less efficient than",
    "easier than", "harder than", "simpler than",
    # ── Evaluations ──
    "in my case", "for me it", "what worked for me",
    "i prefer", "i liked", "i didn't like", "i loved",
    "worth it", "not worth", "waste of money",
    # ── Reviews ──
    "honest review", "my review", "my honest",
    "pros and cons", "advantages and disadvantages",
    "overall rating", "overall experience", "on a scale of",
    # ── Analysis / speculation ──
    "i would say", "seems like", "looks like", "appears to be",
    "it appears that", "it seems that", "my guess is",
    "from my understanding", "in my assessment",
    "the way i see it", "as i see it", "my two cents",
    # ── Advice-giving ──
    "my tip is", "here's a tip", "a word of advice",
    "take my word", "trust me", "in my humble opinion",
    "if you ask me", "let me tell you",
    # ── Hindi opinion phrases ──
    "meri rai", "mera manna", "mere hisaab se",
    "mere experience mein", "maine dekha hai",
    "mujhe lagta hai", "accha hai", "bura hai",
]

_OPINION_WORDS = {
    "opinion", "opinions", "review", "reviews", "experience",
    "suggest", "suggestion", "suggestions", "recommend", "recommendation",
    "prefer", "preference", "advice", "advise",
    "think", "believe", "feel", "feels",
    "better", "worse", "best", "overrated", "underrated",
    "honestly", "frankly", "personally",
    "impressed", "unimpressed", "satisfied", "unsatisfied",
    "amazing", "awesome", "great", "excellent", "fantastic",
    "decent", "okay", "mediocre", "average",
    "worth", "worthwhile", "overpriced", "underpriced",
    "pros", "cons", "alternative", "alternatives",
    "tip", "tips", "trick", "tricks", "hack", "hacks",
    "should", "must", "ought",
    # extra
    "perspective", "viewpoint", "outlook", "stance",
    "assessment", "evaluation", "judgment", "verdict",
    "commendable", "praiseworthy", "noteworthy", "remarkable",
    "disappointing", "lackluster", "subpar",
    "insightful", "informative", "helpful",
    "rating", "ratings", "rated", "ranked",
}

_OPINION_PATTERNS = [
    re.compile(r"\bi\s+(think|believe|feel|suggest|recommend|found|noticed|prefer|liked|loved|enjoyed|appreciated)\b", re.I),
    re.compile(r"\b(in\s+)?my\s+(opinion|experience|view|case|honest|assessment|judgment|understanding)\b", re.I),
    re.compile(r"\b(should|must|ought\s+to|need\s+to)\s+(be|have|improve|change|fix|update|make|provide|implement|consider)\b", re.I),
    re.compile(r"\b(better|worse|best|worst)\s+(than|option|way|choice|alternative|approach|method|solution)\b", re.I),
    re.compile(r"\b(honestly|frankly|personally|definitely|absolutely|undoubtedly|arguably)\b", re.I),
    re.compile(r"\b(would\s+)?(recommend|suggest|advise)\s+(to|that|this|you|everyone|against|highly)\b", re.I),
    re.compile(r"\b(worth|not\s+worth)\s+(it|the|trying|using|visiting|your\s+time)\b", re.I),
    re.compile(r"\bmy\s+(tip|advice|suggestion|recommendation|verdict|assessment|rating)\b", re.I),
    # Sentiment expressions
    re.compile(r"\b(really|quite|pretty|fairly|rather)\s+(good|bad|nice|easy|hard|fast|slow|simple|complex)\b", re.I),
    re.compile(r"\bi\s+(rate|rank|give)\s+(it|this|them)\b", re.I),
    re.compile(r"\b(thumbs\s+up|thumbs\s+down|highly\s+recommended|not\s+recommended)\b", re.I),
]

# ═══════════════════════════════════════════════════════════════════════════════
# INFORMATION DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

_INFO_PHRASES: List[str] = [
    "step by step", "how to apply", "how to get", "how to register",
    "how to download", "how to check", "how to update",
    "documents required", "documents needed", "eligibility criteria",
    "official website", "official portal", "government portal",
    "last date", "due date", "application deadline",
    "apply online", "track application", "check status",
]

_INFO_WORDS = {
    "steps", "step", "process", "procedure", "guide", "tutorial",
    "apply", "application", "form", "document", "documents",
    "required", "requirements", "eligibility", "deadline",
    "available", "launched", "updated", "released", "announced",
    "portal", "website", "online", "link", "download",
    "fee", "fees", "charges", "cost", "free",
    "valid", "validity", "expiry", "renewal", "renew",
    "official", "government", "ministry", "department",
    "notification", "circular", "gazette", "order",
    "benefit", "scheme", "subsidy", "pension", "scholarship",
    "register", "registration", "enroll", "enrollment",
    "verify", "verification", "authenticate", "biometric",
    # extra
    "certificate", "license", "permit", "clearance",
    "ration", "aadhar", "aadhaar", "pan", "passport",
    "domicile", "caste", "income", "voter", "driving",
    "criteria", "conditions", "provisions", "rules", "regulations",
    "format", "template", "sample", "specimen",
    "branch", "district", "tehsil", "taluka", "municipality",
    "helpline", "toll free", "customer care", "grievance cell",
}

# ═══════════════════════════════════════════════════════════════════════════════
# PROBLEM SUB-CATEGORY DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

_CATEGORY_SIGNALS: Dict[str, List[str]] = {
    "complaint": [
        "complaint", "poor service", "bad experience", "worst",
        "terrible", "pathetic", "rude", "misbehaved", "waste of time",
        "disappointed", "disgusted", "horrible", "nightmare",
        "unacceptable", "deplorable", "appalling", "outrageous",
        "fed up", "had enough", "sick and tired",
    ],
    "issue": [
        "error", "bug", "crash", "not working", "down", "failed",
        "glitch", "outage", "offline", "broken", "not opening",
        "otp not", "payment failed", "login failed",
        "timeout", "freeze", "frozen", "malfunction",
        "server error", "502", "503", "404", "500",
    ],
    "grievance": [
        "bribe", "corrupt", "harassment", "scam", "fraud", "illegal",
        "cheated", "extortion", "malpractice", "negligence",
        "demanded money", "asked for bribe", "under the table",
        "RTI", "FIR", "police complaint",
    ],
    "help_needed": [
        "help me", "please help", "what to do", "how to fix",
        "facing issue", "facing problem", "need help", "urgent",
        "anyone else facing", "same issue", "how to solve",
        "can someone help", "please guide", "any solution",
        "stuck with", "unable to proceed",
    ],
}


def _detect_problem_category(text: str) -> str:
    """Detect the sub-category of a problem."""
    lower = text.lower()
    scores: Dict[str, int] = {cat: 0 for cat in _CATEGORY_SIGNALS}
    for cat, signals in _CATEGORY_SIGNALS.items():
        for signal in signals:
            if signal in lower:
                scores[cat] += 1
    best = max(scores, key=scores.get)  # type: ignore[arg-type]
    return best if scores[best] > 0 else "general"


def classify_content(text: str) -> str:
    """Classify text as 'information', 'opinion', or 'problem'.

    Returns
    -------
    str
        One of ``"information"``, ``"opinion"``, or ``"problem"``.
    """
    if not text or not text.strip():
        return "information"

    lower = text.lower()
    problem_score = 0
    opinion_score = 0
    info_score = 0

    # ── Problem scoring ───────────────────────────────────────────────────
    for phrase in _PROBLEM_PHRASES:
        if phrase in lower:
            problem_score += 3
    for pattern in _PROBLEM_PATTERNS:
        if pattern.search(text):
            problem_score += 2
    for word in _PROBLEM_WORDS:
        if re.search(r'\b' + re.escape(word) + r'\b', lower):
            problem_score += 1

    # ── Opinion scoring ───────────────────────────────────────────────────
    for phrase in _OPINION_PHRASES:
        if phrase in lower:
            opinion_score += 3
    for pattern in _OPINION_PATTERNS:
        if pattern.search(text):
            opinion_score += 2
    for word in _OPINION_WORDS:
        if re.search(r'\b' + re.escape(word) + r'\b', lower):
            opinion_score += 1

    # ── Information scoring ───────────────────────────────────────────────
    for phrase in _INFO_PHRASES:
        if phrase in lower:
            info_score += 3
    for word in _INFO_WORDS:
        if re.search(r'\b' + re.escape(word) + r'\b', lower):
            info_score += 1

    # ── Negation awareness ────────────────────────────────────────────────
    # "not a problem" / "no issues" should reduce problem score
    negation_patterns = [
        re.compile(r"\b(not\s+a|no\s+real|no\s+major|without\s+any)\s+(problem|issue|complaint|trouble)\b", re.I),
        re.compile(r"\b(no\s+issues?|no\s+problems?|no\s+complaints?)\b", re.I),
        re.compile(r"\b(issue|problem)\s+free\b", re.I),
    ]
    for np in negation_patterns:
        if np.search(text):
            problem_score = max(0, problem_score - 4)
            info_score += 2

    # ── Decision (priority: problem > opinion > information) ──────────────
    if problem_score >= 2 and problem_score >= opinion_score and problem_score >= info_score:
        return "problem"
    if opinion_score >= 2 and opinion_score > info_score:
        return "opinion"
    return "information"


def classify_content_detailed(text: str) -> Dict[str, Any]:
    """Classify text with sub-category details and language detection.

    Returns
    -------
    dict
        Keys: content_type, problem_category (if problem),
              lang_code, lang_name
    """
    content_type = classify_content(text)
    lang = detect_language(text)
    result: Dict[str, Any] = {
        "content_type": content_type,
        "lang_code": lang["lang_code"],
        "lang_name": lang["lang_name"],
    }
    if content_type == "problem":
        result["problem_category"] = _detect_problem_category(text)
    return result


def classify_results(
    results: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split results into (information, opinions, problems).

    Returns
    -------
    tuple of (list, list, list)
        ``(information_items, opinion_items, problem_items)``
    """
    information: List[Dict[str, Any]] = []
    opinions: List[Dict[str, Any]] = []
    problems: List[Dict[str, Any]] = []

    for item in results:
        combined = f"{item.get('title', '')} {item.get('text', '')}"
        detail = classify_content_detailed(combined)
        item["content_type"] = detail["content_type"]
        item["lang_code"] = detail["lang_code"]
        item["lang_name"] = detail["lang_name"]

        if detail["content_type"] == "problem":
            item["problem_category"] = detail.get("problem_category", "general")
            problems.append(item)
        elif detail["content_type"] == "opinion":
            opinions.append(item)
        else:
            information.append(item)

    return information, opinions, problems
