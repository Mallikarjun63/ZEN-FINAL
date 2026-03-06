"""
intelligence/romanized_detector.py
───────────────────────────────────
Detects romanized Indian language text written in Latin script
(e.g. "bahut accha" = Hindi, "tumba chennagi" = Kannada).

Returns the most likely source language code so the translate
endpoint can use the correct language pair (e.g. kn|en).
"""
from __future__ import annotations

import re
from typing import Optional

# ═══════════════════════════════════════════════════════════════════════════════
# ROMANIZED WORD → LANGUAGE MAPPING
# Each language has common romanized words/phrases that identify it.
# ═══════════════════════════════════════════════════════════════════════════════

_ROMANIZED_WORDS: dict[str, list[str]] = {
    # ── Hindi (hi) ────────────────────────────────────────────────────────
    "hi": [
        "accha", "acha", "bahut", "bhai", "bhiya", "bohot", "bilkul",
        "chahiye", "chalo", "dekho", "dekha", "dost", "ghar", "humko",
        "haan", "hai", "hoga", "humne", "iska", "jaldi", "kaise",
        "karo", "karta", "karein", "karega", "koi", "kuch", "kya",
        "lekin", "liye", "matlab", "mein", "mera", "meri", "mere",
        "milta", "milega", "mujhe", "nahi", "nahin", "paisa", "paise",
        "pata", "raha", "rahi", "rishwat", "sahi", "samajh", "sarkari",
        "sasta", "seedha", "sochna", "subah", "suno", "theek", "thik",
        "tumhara", "tumhari", "uska", "uski", "waala", "wala", "yaar",
        "zaroor", "zaruri", "zyada", "aadhar", "aadhaar",
        "achha", "arrey", "aapka", "aapko", "aapne", "abhi",
        "pareshaan", "pareshan", "mushkil", "dikkat", "takleef",
        "kaam", "kaamchor", "dhandha", "jugaad", "lootna",
        "ghoos", "rishtedaar", "beimaan", "bewakoof", "gadha",
        "bohut", "bohat", "bhot", "bohot", "ganda", "bekaar",
        "alag", "agar", "baaki", "baat", "batao", "bataya",
        "chota", "bada", "chhota", "dhyan", "dimag", "dusra",
        "gaya", "gayi", "gaye", "hogaya", "hogayi", "humara",
        "jaao", "jao", "jaa", "kahan", "kahaan", "kahin",
        "khud", "kitna", "kitne", "lagta", "lagti", "laga",
        "maang", "maan", "milna", "nikalte", "padha", "padhi",
        "pahle", "pehle", "poori", "pura", "ruk", "ruko",
        "saath", "samay", "sochna", "sunna", "taraf", "upar",
        "wahan", "woh", "yahan", "yahaan", "zara",
    ],

    # ── Kannada (kn) ──────────────────────────────────────────────────────
    "kn": [
        # ── Core verbs & forms ────────────────────────────────────────────
        "maadi", "maadu", "madkolodu", "madkoli", "madkolli", "maadoke",
        "madbekku", "maadbeeku", "maadbekagide", "madthaare", "madthini",
        "maadtha", "maadthaaidini", "maadiddini", "maadidru", "maadilla",
        "maadbidthu", "maadkolli", "maadkobeku", "maadkotini",
        "heli", "helthini", "helthaare", "helboodu", "helidru", "helbekku",
        "helbidi", "helkodi", "helodu", "heliro",
        "baa", "banni", "barthini", "barthare", "bartheera", "baralla",
        "baarti", "barbahudu", "barbekku", "barodu", "barthaare",
        "hogu", "hogthini", "hogthare", "hogbahudu", "hogbekaagide",
        "hogona", "hogbidi", "hogiro", "hogidru",
        "nodu", "nodthini", "nodthare", "nodona", "nodiro", "nodi",
        "nodbeku", "nodbidi", "nodkolli", "noduva",
        "kodu", "kodthini", "kodthare", "kodona", "kodiro", "kodi",
        "beku", "beda", "bedagide", "bekagide", "bekaagide",
        "iru", "irthini", "iro", "irodu", "irthaare", "irbekku",
        "irolla", "iroalla",
        "siguthe", "sigalla", "sigthade", "sigthilla", "sigodu",
        "siguththade", "sigthira",
        "gotthu", "gothilla", "gothaagide", "gottagtide", "gottaagide",
        "aagide", "agide", "agutte", "agiro", "agalla", "agtide",
        "aagbidutte", "aagbidthu", "aagiralla", "aagilla",
        "ide", "illa", "ilde", "illavalla", "ideyalla",
        "kaayoke", "kelsakke", "kelasakke",
        "haakthini", "haakiro", "haaki", "haakodu",
        # ── Informal / suffix verb forms common in YouTube ─────────────────
        "madodu", "barodu", "hododu", "helodu", "nododu", "sigodu",
        "togodu", "kalodu", "haakodu",
        "madiro", "bariro", "hodiro", "heliro", "nodiro",
        "madidya", "bardya", "hodya", "heldya",
        "madbitre", "barbitre", "hodbitre",
        "madkond", "barkond", "nodkond",
        "maddaaga", "bardaaga", "noddaaga",
        "madsakaagilla", "barsakaagilla",
        # ── Pronouns & people ─────────────────────────────────────────────
        "naanu", "nanu", "nan", "nange", "nanage", "nannu",
        "neevu", "nimma", "nim", "nimdu", "nimge",
        "avanu", "avalu", "avaru", "avru",
        "namma", "namdu", "namge",
        "ivaru", "ivru", "avru",
        "maga", "magalu", "makkalu",
        "guru", "anna", "akka", "amma", "appa",
        "hunda", "hennu", "manushya", "jana",
        # ── Question words ────────────────────────────────────────────────
        "yaake", "hege", "heg", "yaavaga", "yelli", "elli",
        "yaaru", "yenu", "enu", "en", "yeshtu", "eshtu",
        "yaavudu", "aaavdu", "yavaga", "yeli",
        "hegidira", "hegiddiya", "hegide",
        # ── Adjectives & adverbs ──────────────────────────────────────────
        "chennagi", "channagi", "olle", "ketta", "dodda", "chikka",
        "hosa", "halae", "tumba", "thumba", "swalpa", "solpa",
        "bahala", "jasti", "kammi", "bejaar", "khushi",
        "chennaagide", "chennagide", "olleyadhu",
        # ── Common nouns ──────────────────────────────────────────────────
        "mane", "kelasa", "duddu", "uru", "gaadi",
        "oota", "neeru", "haalu", "hesaru", "bhaasha",
        "sarkaara", "sarkaari", "aafeesu", "shaale",
        "aaspathre", "angadi", "devru",
        "kaarana", "kaaryakrama", "samasyé",
        # ── Connectors & misc ─────────────────────────────────────────────
        "mattu", "aadre", "yaakandre", "haage", "hange",
        "houdu", "alla", "alva", "amele", "aste",
        "saaku", "saakaagide", "paravagilla",
        "dhanyavaada", "dhanyavaadagalu",
        "ondu", "eradu", "mooru", "nalku",
        "ivattu", "naale", "ninne", "eega", "modallu",
        "koodi", "koti", "obba", "onde",
        # ── YouTube common terms ──────────────────────────────────────────
        "dayavittu", "please", "nanige", "nimige",
        "yaarige", "yellarigu", "illi", "ivalaga",
        "bagge", "belagge", "bere", "esta",
        "kelsa", "kelsakkagi", "aag", "aagi",
        "iro", "irro", "idu", "adu",
        # ── Postpositions / suffixes ──────────────────────────────────────
        "alli", "inda", "mele", "kade", "jote",
        "matte", "innomme", "athva",
        # ── Missing verb forms from real comments ─────────────────────────
        "madbeku", "madbodu", "madboda", "madkobeku",
        "madikondu", "madiskolodu", "madisi",
        "akbeku", "aagbeku", "irbeku", "barbeku", "hogbeku",
        "barutaa", "barutta", "bartaade", "bartade", "bartaidini",
        "hogtaare", "hogtini",
        "tilisi", "tilsi", "tilikolodu", "tilikodi",
        "gottirlilla", "gottirolla",
        "maadidare",
        "chanage", "changge",
        # ── Everyday words from real YouTube comments ─────────────────────
        "iga", "ivaga", "evga", "eevaga",
        "nandu", "nannadu", "avnadu", "avladu",
        "tara", "taraha", "nag", "nimage",
        "hage", "yengaadru", "ellaadruu",
        "yaavudaadru", "yaaradru",
        "nodidya", "bandidya", "hogidya",
    ],

    # ── Tamil (ta) ─────────────────────────────────────────────────────────
    "ta": [
        "aanalum", "aana", "aamaanda", "aamaanga",
        "aamam", "acchu", "adhu", "anga", "antha", "ange",
        "anna", "appa", "appadi", "approm", "athu",
        "azhaga", "dhaan", "enna", "enaku", "enakku",
        "epdi", "eppadi", "eppo", "ethuku",
        "idhu", "inga", "irukku", "iruku",
        "kaalai", "kashtam", "konjam", "la",
        "machi", "machan", "mudiyala", "mudiyathu",
        "naan", "nalla", "nalladhu", "nallaa", "nanba",
        "onnu", "onnum", "oruththan", "paaru",
        "pannalam", "pannu", "pannunga", "paravala",
        "poga", "pogalaam", "poi", "polam",
        "puriyala", "puriyuthu", "romba",
        "sari", "seri", "sollu", "sollunga",
        "sollungal", "solli", "thambi", "thala",
        "theriyala", "theriyum", "theriyuthu",
        "vaanga", "vanakkam", "varadhu", "varuma",
        "venum", "vendum", "vera", "yaaru",
    ],

    # ── Telugu (te) ────────────────────────────────────────────────────────
    "te": [
        "aagandi", "aina", "akkada", "ame", "andi",
        "annaru", "appudu", "avunu", "ayithe",
        "bagundi", "baguntundi", "bavundi",
        "chala", "cheppandi", "chepparu", "chesaru",
        "cheyyandi", "chusi", "chudu", "daniki",
        "ela", "em", "emi", "emandi",
        "enduku", "eppudu", "evaru", "evvaru",
        "gaani", "ikkada", "inka", "kaakapothey",
        "kadhu", "kaani", "kaadu", "kakunda",
        "ledu", "manchi", "mandu", "meeru",
        "meeku", "nenu", "neeku", "raadu",
        "randi", "ravali", "sarley", "telidu",
        "telusu", "undhi", "vachindi", "vaddu",
        "vastundi", "vellatam", "yekkada",
    ],

    # ── Bengali (bn) ───────────────────────────────────────────────────────
    "bn": [
        "achhe", "ache", "amake", "ami", "amra", "apnake",
        "bhalo", "bhaloi", "bolchhi", "bujhte", "cholun",
        "dhonnobad", "didi", "ekhon", "eta", "hobe",
        "hoyeche", "jani", "keno", "kemon", "khub",
        "ki", "kichhu", "kore", "korte", "kothay",
        "lagbe", "lagche", "nei", "onek", "opor",
        "parbe", "parbo", "shotti", "tobe", "tumi",
    ],

    # ── Marathi (mr) ───────────────────────────────────────────────────────
    "mr": [
        "aahe", "aamhi", "aaple", "aapla", "aata",
        "baryach", "changla", "changlay", "dya",
        "goshthi", "hota", "hoy", "kadhi", "kaahi",
        "karan", "kasa", "kashi", "kela", "kuthe",
        "mala", "mhanje", "naahi", "nahi", "pahije",
        "tarihi", "tumhi", "tyala", "zala", "zalay",
    ],

    # ── Gujarati (gu) ──────────────────────────────────────────────────────
    "gu": [
        "bhai", "chhe", "kem", "majama", "nathi",
        "saaru", "tamaru", "tame", "thay", "thyu",
    ],

    # ── Malayalam (ml) ──────────────────────────────────────────────────────
    "ml": [
        "aanu", "alla", "allenkil", "ariyam", "ariyilla",
        "cheyyam", "enthu", "evidey", "ini", "ithinu",
        "kollam", "mathi", "ningal", "njan", "padam",
        "pattilla", "pinne", "sheriyaanu", "venda",
    ],
}

# Precompile word patterns for fast matching
_COMPILED: dict[str, list[re.Pattern]] = {}
for _lang, _words in _ROMANIZED_WORDS.items():
    _COMPILED[_lang] = [
        re.compile(r'\b' + re.escape(w) + r'\b', re.I)
        for w in _words
    ]


def detect_romanized_language(text: str) -> Optional[str]:
    """Detect if text contains romanized Indian language words.

    Scans the text against known romanized word lists for multiple
    Indian languages. Returns the language code with the highest
    match count, or None if no significant matches found.

    Parameters
    ----------
    text : str
        Input text to analyze.

    Returns
    -------
    str or None
        Language code (e.g. 'hi', 'kn', 'ta') or None if
        no romanized language detected (i.e. plain English).
    """
    if not text or len(text.strip()) < 3:
        return None

    scores: dict[str, int] = {}
    for lang, patterns in _COMPILED.items():
        count = 0
        for pat in patterns:
            matches = pat.findall(text)
            count += len(matches)
        if count > 0:
            scores[lang] = count

    if not scores:
        return None

    best_lang = max(scores, key=scores.get)  # type: ignore
    best_count = scores[best_lang]

    # Need at least 2 word matches to be confident
    word_count = len(text.split())
    if best_count >= 2 or (best_count >= 1 and word_count <= 5):
        return best_lang

    return None
