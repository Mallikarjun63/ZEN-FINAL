"""
intelligence/romanized_translator.py
─────────────────────────────────────
Local dictionary-based translator for romanized Indian languages.

Google Translate cannot handle romanized Kannada / Tamil / Telugu
written in Latin script. This module provides word-level translation
using comprehensive dictionaries.

Workflow:
  1. Detect which language the romanized text belongs to
  2. Look up each word/phrase in the dictionary
  3. Produce English output
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

# ═══════════════════════════════════════════════════════════════════════════════
# ROMANIZED → ENGLISH DICTIONARIES
# Phrases checked first (longest match), then individual words.
# ═══════════════════════════════════════════════════════════════════════════════

# ── Kannada ────────────────────────────────────────────────────────────────────
_KN_PHRASES: Dict[str, str] = {
    "tumba chennagi": "very good",
    "tumba chenna": "very good",
    "chennagide": "it's good",
    "chennaagide": "it's good",
    "chennagi ide": "it's good",
    "chennagi ide guru": "it's good bro",
    "super aagide": "it's super",
    "thumba chennagi": "very good",
    "nange gottu": "I know",
    "nange gothilla": "I don't know",
    "nange gothilla guru": "I don't know bro",
    "nange ishtaaytu": "I liked it",
    "nange ishta aaytu": "I liked it",
    "nanage ishtaaytu": "I liked it",
    "nange arthavaaytu": "I understood",
    "nange artha aaytu": "I understood",
    "yaake guru": "why bro",
    "en guru": "what bro",
    "en maadodu": "what to do",
    "yenu maadodu": "what to do",
    "yen maadodu": "what to do",
    "hege maadodu": "how to do it",
    "hege maadbekku": "how to do it",
    "yaavaga barthira": "when will you come",
    "ella ok": "everything is ok",
    "ella sari": "everything is right",
    "paravagilla": "it's okay / no problem",
    "olleyadhu": "it's good",
    "olle video": "good video",
    "kelsa aagide": "work is done",
    "kelsa aagilla": "work is not done",
    "bahala chennagi": "very well",
    "bahala olle": "very good",
    "thank you guru": "thank you bro",
    "thanks guru": "thanks bro",
    "thanks maga": "thanks dude",
    "nim video": "your video",
    "nanna hesaru": "my name",
    "nim hesaru enu": "what is your name",
    "enu aaytu": "what happened",
    "yenu aaytu": "what happened",
    "hogona banni": "let's go",
    "banni": "come",
    "hogona": "let's go",
    "gottagtide": "I know",
    "gottaagide": "I know",
    "help maadi": "please help",
    "swalpa help maadi": "please help a little",
    "obba manushya": "one person",
    "nanna problem": "my problem",
    "sarkaara kodi": "government please give",
    "sarkaara maadi": "government please do it",
    "yelli siguthe": "where can I get it",
    "elli siguthe": "where can I get it",
    "yelli ide": "where is it",
    "elli ide": "where is it",
    "yaavaga siguthe": "when will I get it",
    "maadtha iddini": "I am doing",
    "maadtha idini": "I am doing",
    "solpa wait maadi": "please wait a little",
    "ondu nimsha": "one minute",
    "nodona": "let's see",
    "nodi": "look/see",
}

_KN_WORDS: Dict[str, str] = {
    # Pronouns & people
    "naanu": "I", "nanu": "I", "nan": "my", "nange": "to me", "nanage": "to me",
    "nannu": "me", "nanige": "to me",
    "neevu": "you", "nimma": "your", "nim": "your", "nimdu": "yours", "nimge": "to you",
    "nimige": "to you",
    "avanu": "he", "avalu": "she", "avaru": "they", "avru": "they",
    "namma": "our", "namdu": "ours", "namge": "to us",
    "ivaru": "this person", "ivru": "this person",
    "maga": "dude", "magalu": "daughter", "makkalu": "children",
    "guru": "bro", "anna": "brother", "akka": "sister",
    "amma": "mother", "appa": "father", "ajji": "grandmother",
    "thatha": "grandfather", "manushya": "person", "jana": "people",
    "hunda": "boy", "hennu": "girl", "sir": "sir",
    # ── Core Verbs ────────────────────────────────────────────────────────
    "maadi": "do", "maadu": "do", "madbeeku": "must do", "madbekku": "must do",
    "maadbeeku": "must do", "maadoke": "to do", "maadbekagide": "need to do",
    "maadtha": "doing", "madthini": "I do", "madthaare": "they do",
    "maadthaaidini": "I am doing", "maadiddini": "I did",
    "maadidru": "they did", "maadilla": "didn't do",
    "maadbidthu": "done", "maadkolli": "do it yourself",
    "maadkobeku": "must do it", "maadkotini": "I'll do it",
    "madkolodu": "to do it", "madkoli": "do it",
    "heli": "tell", "helthini": "I tell", "helthaare": "they tell",
    "helboodu": "told", "helidru": "they told", "helbekku": "must tell",
    "helbidi": "just tell", "helkodi": "please tell", "helodu": "to tell",
    "heliro": "telling",
    "baa": "come", "banni": "come", "barthini": "I'll come", "barthare": "they'll come",
    "bartheera": "will you come", "baralla": "won't come",
    "baarti": "coming", "barbahudu": "can come", "barbekku": "must come",
    "barodu": "to come", "barthaare": "they come",
    "hogu": "go", "hogthini": "I'll go", "hogthare": "they'll go",
    "hogbahudu": "can go", "hogbekaagide": "need to go",
    "hogona": "let's go", "hogbidi": "just go", "hogiro": "going",
    "hogidru": "they went",
    "nodu": "see", "nodthini": "I'll see", "nodthare": "they see",
    "nodona": "let's see", "nodiro": "seeing", "nodi": "look",
    "nodbeku": "must see", "nodbidi": "just see", "nodkolli": "look at it",
    "noduva": "will see",
    "kodu": "give", "kodthini": "I give", "kodthare": "they give",
    "kodona": "let's give", "kodiro": "giving", "kodi": "give",
    "beku": "want", "beda": "don't want",
    "bedagide": "don't need it", "bekagide": "is needed", "bekaagide": "is needed",
    "agide": "has become", "aagide": "has become", "agiro": "is happening",
    "agutte": "is becoming", "agalla": "won't happen", "agtide": "is happening",
    "aagbidutte": "will happen", "aagbidthu": "happened",
    "aagiralla": "hasn't happened", "aagilla": "didn't happen",
    "iru": "stay", "irthini": "I'll stay", "iro": "staying",
    "irodu": "to be", "irthaare": "they stay", "irbekku": "must stay",
    "irolla": "won't stay", "iroalla": "won't stay",
    "siguthe": "will get", "sigalla": "won't get", "sigthade": "not available",
    "sigthilla": "not available", "sigodu": "to get",
    "siguththade": "not available", "sigthira": "getting",
    "gotthu": "know", "gothilla": "don't know",
    "gothaagide": "came to know", "gottagtide": "I know",
    "gottaagide": "I know",
    "ide": "is", "illa": "no", "ilde": "without",
    "illavalla": "isn't it", "ideyalla": "isn't it",
    "barthe": "coming", "kaayoke": "to wait",
    "kelsakke": "for work", "kelasakke": "for work",
    "haakthini": "I'll put", "haakiro": "putting", "haaki": "put",
    "haakodu": "to put",
    # ── Informal YouTube verb forms ───────────────────────────────────────
    "madodu": "to do", "maadodu": "to do", "barodu": "to come", "hododu": "to go",
    "helodu": "to tell", "nododu": "to see", "togodu": "to take",
    "kalodu": "to learn",
    "madiro": "doing", "bariro": "coming", "hodiro": "going",
    "nodiro": "seeing",
    "madidya": "did you do", "bardya": "did you come",
    "hodya": "did you go", "heldya": "did you tell",
    "madbitre": "if you do", "barbitre": "if you come", "hodbitre": "if you go",
    "madkond": "doing it", "barkond": "coming along", "nodkond": "watching",
    "maddaaga": "while doing", "bardaaga": "when coming", "noddaaga": "while watching",
    "madsakaagilla": "couldn't do", "barsakaagilla": "couldn't come",
    # ── Question words ────────────────────────────────────────────────────
    "yaake": "why", "hege": "how", "heg": "how",
    "yaavaga": "when", "yavaga": "when",
    "yelli": "where", "elli": "where", "yeli": "where",
    "yaaru": "who", "yenu": "what", "enu": "what", "en": "what",
    "yeshtu": "how much", "eshtu": "how much",
    "yaavudu": "which", "aaavdu": "which",
    "hegidira": "how are you", "hegiddiya": "how are you", "hegide": "how is it",
    # ── Adjectives ────────────────────────────────────────────────────────
    "chennagi": "well", "channagi": "well", "olle": "good", "ketta": "bad",
    "dodda": "big", "chikka": "small", "hosa": "new", "halae": "old",
    "tumba": "very", "thumba": "very", "swalpa": "little", "solpa": "little",
    "bahala": "very", "jasti": "more", "kammi": "less",
    "bejaar": "sad", "khushi": "happy",
    "chennaagide": "it's good", "chennagide": "it's good", "olleyadhu": "it's good",
    # ── Common nouns ──────────────────────────────────────────────────────
    "mane": "house", "kelasa": "work", "kelsa": "work",
    "duddu": "money", "uru": "city", "gaadi": "car",
    "oota": "food", "neeru": "water", "haalu": "milk",
    "hesaru": "name", "bhaasha": "language",
    "sarkaara": "government", "sarkaari": "government",
    "aafeesu": "office", "shaale": "school",
    "aaspathre": "hospital", "angadi": "shop", "devru": "God",
    "kaarana": "reason", "kaaryakrama": "program",
    "video": "video", "phone": "phone",
    "aadhar": "Aadhaar", "card": "card",
    # ── Time ──────────────────────────────────────────────────────────────
    "ivattu": "today", "naale": "tomorrow", "ninne": "yesterday",
    "eega": "now", "amele": "later", "modallu": "first",
    # ── Connectors & misc ─────────────────────────────────────────────────
    "mattu": "and", "aadre": "but", "yaakandre": "because",
    "haage": "like that", "hange": "like that",
    "houdu": "yes", "alla": "not",
    "saaku": "enough", "saakaagide": "it's enough",
    "paravagilla": "no problem",
    "dhanyavaada": "thank you", "dhanyavaadagalu": "thanks",
    "super": "super", "nice": "nice", "ok": "ok",
    "kaayoke": "to wait", "sigoke": "to get",
    "koodi": "also", "ondu": "one",
    "eradu": "two", "mooru": "three", "nalku": "four",
    "dayavittu": "please",
    "alva": "right?", "aste": "only", "bagge": "about",
    "belagge": "in the morning", "bere": "other", "esta": "how much",
    "kelsakkagi": "for work",
    "aag": "become", "aagi": "having become",
    "idu": "this", "adu": "that",
    "update": "update", "download": "download", "next": "next",
    "procedure": "procedure", "please": "please",
    # ── Postpositions / suffixes (from real YouTube comments) ──────────
    "alli": "in", "inda": "from", "ge": "to", "kke": "to/for",
    "mele": "on/above", "kade": "towards", "jote": "with",
    "athva": "or", "matte": "again", "innomme": "once more",
    # ── Missing verb forms (from real comments) ───────────────────────
    "madbeku": "must do", "madbodu": "should do", "madboda": "shall I do",
    "madkobeku": "must do it", "madikondu": "having done",
    "madiskolodu": "to get it done", "madisi": "got it done",
    "akbeku": "must become", "aagbeku": "must happen",
    "irbeku": "must be", "barbeku": "must come", "hogbeku": "must go",
    "barutaa": "will come", "barutta": "will come", "bartaade": "will come",
    "bartade": "will come", "bartaidini": "I am coming",
    "hogtaare": "they will go", "hogtini": "I will go",
    "tilisi": "inform/tell me", "tilsi": "inform",
    "tilikolodu": "to inform", "tilikodi": "please inform",
    "gottirlilla": "didn't know", "gottirolla": "didn't know",
    "madbitre": "if you do", "maadidare": "if done",
    "chanage": "properly", "changge": "properly", "channagi": "properly",
    # ── Common YouTube words missing ──────────────────────────────────
    "iga": "now", "ivaga": "now", "evga": "now", "eevaga": "now",
    "nandu": "mine", "nannadu": "mine", "nimdu": "yours",
    "nandu": "mine", "avnadu": "his", "avladu": "hers",
    "tara": "like/bring", "taraha": "like/type",
    "nag": "to me", "nimage": "to you",
    "du": "of", "ddu": "of",
    "hage": "like this", "haage": "like that", "hange": "like that",
    "yengaadru": "somewhere", "ellaadruu": "anywhere",
    "yaavudaadru": "any", "yaaradru": "someone",
    "nodidya": "did you see", "madidya": "did you do",
    "bandidya": "did you come", "hogidya": "did you go",
    "spelling": "spelling", "application": "application",
    "wrong": "wrong", "correct": "correct", "change": "change",
    "family": "family", "address": "address", "name": "name",
    "father": "father", "mother": "mother", "date": "date",
    "birth": "birth", "mobile": "mobile", "number": "number",
    "online": "online", "office": "office", "centre": "centre",
    # ── More real YouTube Kannada words (from server logs) ────────────
    "tugondini": "I took", "tugond": "took", "togondini": "I took",
    "togond": "took", "toristide": "showed",
    "torisi": "show", "toristhini": "I'll show", "torsu": "show",
    "agi": "having become", "aagiro": "is happening",
    "madill": "didn't do", "madilla": "didn't do",
    "bartaidya": "will you come", "hogidya": "did you go",
    "nodidra": "did they see", "madidra": "did they do",
    "bandru": "they came", "hogidru": "they went",
    "bartha": "coming", "hogtha": "going", "madtha": "doing",
    "status": "status", "amount": "amount", "push": "push",
    "payment": "payment", "failed": "failed", "half": "half",
    "year": "year", "particular": "particular",
    "scholarship": "scholarship", "labour": "labour",
    "ede": "is there", "ide": "is",
    "card": "card", "apply": "apply",
    "brother": "brother", "bro": "bro",
    "sir": "sir", "madam": "madam",
}

# ── Tamil ──────────────────────────────────────────────────────────────────────
_TA_PHRASES: Dict[str, str] = {
    "romba nalla": "very good",
    "nalla irukku": "it's good",
    "nalla video": "good video",
    "super video": "super video",
    "enakku pudichu": "I liked it",
    "enakku pudichirukku": "I liked it",
    "enakku theriyum": "I know",
    "enakku theriyala": "I don't know",
    "enna panradhu": "what to do",
    "enna pannanum": "what must we do",
    "epdi pannanum": "how to do it",
    "epdi panradhu": "how to do it",
    "panna mudiyala": "couldn't do it",
    "mudiyala da": "couldn't do it man",
    "sollu da": "tell me man",
    "vaanga da": "come man",
    "nalla iruku": "it's good",
    "thanks da": "thanks man",
    "thanks machi": "thanks buddy",
    "help pannunga": "please help",
    "help pannu": "please help",
}

_TA_WORDS: Dict[str, str] = {
    "naan": "I", "en": "my", "enakku": "to me", "enna": "what/me",
    "nee": "you", "unga": "your", "ungalukku": "to you",
    "avan": "he", "aval": "she", "avanga": "they",
    "romba": "very/much", "konjam": "little/some",
    "nalla": "good/well", "ketta": "bad",
    "irukku": "is/exists", "iruku": "is/exists",
    "illa": "no/not", "ille": "no/not",
    "theriyum": "know", "theriyala": "don't know",
    "puriyuthu": "understand", "puriyala": "don't understand",
    "vanakkam": "hello/greetings",
    "aamam": "yes", "sari": "okay/right",
    "pannu": "do", "pannunga": "please do",
    "pannalam": "can do", "panna": "to do",
    "sollu": "tell", "sollunga": "please tell",
    "poga": "to go", "pogalaam": "let's go",
    "vaanga": "come", "vaa": "come",
    "paaru": "see/look", "paarunga": "please see",
    "thambi": "brother", "anna": "elder brother",
    "machi": "buddy", "machan": "buddy/friend",
    "da": "man", "di": "dear",
    "thala": "boss/bro",
    "kashtam": "difficult", "mudiyala": "can't do",
    "mudiyathu": "impossible",
    "epdi": "how", "eppadi": "how",
    "enga": "where", "ethuku": "why",
    "eppo": "when", "yaaru": "who",
    "idhu": "this", "adhu": "that", "athu": "that",
    "padam": "movie/picture", "padam": "movie/picture",
    "nanba": "friend", "video": "video", "super": "super",
}

# ── Telugu ─────────────────────────────────────────────────────────────────────
_TE_PHRASES: Dict[str, str] = {
    "chala bagundi": "very good",
    "chala bavundi": "very good",
    "bagundi video": "good video",
    "manchi video": "good video",
    "naaku telidu": "I don't know",
    "naaku telusu": "I know",
    "em cheyali": "what to do",
    "ela cheyali": "how to do it",
    "help cheyandi": "please help",
    "thanks andi": "thank you sir",
}

_TE_WORDS: Dict[str, str] = {
    "nenu": "I", "naaku": "to me", "naa": "my",
    "meeru": "you", "meeku": "to you",
    "adi": "she", "vaadu": "he", "vaallu": "they",
    "chala": "very/much", "koncham": "little",
    "manchi": "good", "cheddha": "bad",
    "undi": "is/exists", "undhi": "is/exists",
    "ledu": "no/not", "lekunda": "without",
    "telusu": "know", "telidu": "don't know",
    "avunu": "yes", "kadhu": "no", "kaadu": "no",
    "cheyandi": "please do", "cheyali": "must do",
    "randi": "please come", "vellandi": "please go",
    "cheppandi": "please tell", "chudandi": "please see",
    "andi": "sir/madam(respect)", "anna": "brother",
    "bagundi": "good/fine", "bavundi": "good/fine",
    "enduku": "why", "eppudu": "when",
    "ekkada": "where", "ela": "how", "evaru": "who",
    "emi": "what", "em": "what",
    "video": "video", "super": "super",
}

# ── Hindi ──────────────────────────────────────────────────────────────────────
_HI_PHRASES: Dict[str, str] = {
    "bahut accha": "very good",
    "bohot accha": "very good",
    "bahut acha": "very good",
    "bahut badiya": "very nice",
    "mujhe pasand aaya": "I liked it",
    "kya baat hai": "what a thing / wow",
    "mast video": "great video",
    "bahut mast": "very cool",
    "kaise kare": "how to do",
    "kaise hoga": "how will it happen",
    "kya karu": "what should I do",
    "kuch nahi": "nothing",
    "pata nahi": "I don't know",
    "mujhe nahi pata": "I don't know",
    "help karo": "please help",
    "please help karo": "please help",
    "sab theek": "all fine",
    "sab sahi": "all right",
    "bahut dhanyavaad": "thank you very much",
}

_HI_WORDS: Dict[str, str] = {
    "accha": "good", "acha": "good", "achha": "good",
    "bhai": "brother", "bhaiya": "brother", "yaar": "friend",
    "dost": "friend", "guru": "bro",
    "bahut": "very", "bohot": "very", "bohut": "very",
    "mast": "great", "badiya": "nice",
    "kya": "what", "kaise": "how", "kahan": "where",
    "kab": "when", "kaun": "who", "kyun": "why",
    "hai": "is", "hoga": "will be", "tha": "was",
    "nahi": "not/no", "nahin": "not/no", "haan": "yes",
    "theek": "fine/ok", "thik": "fine/ok", "sahi": "right/correct",
    "karo": "do", "karta": "does", "karega": "will do",
    "bolo": "speak/tell", "dekho": "see/look", "suno": "listen",
    "mujhe": "to me", "mera": "my", "mere": "my",
    "tumhara": "your", "uska": "his/her",
    "paisa": "money", "paise": "money",
    "sarkari": "government", "ghar": "house",
    "kaam": "work", "samajh": "understand",
    "zaroor": "definitely", "zaruri": "necessary",
    "arrey": "hey", "abhi": "now", "jaldi": "quickly",
    "lekin": "but", "aur": "and", "ya": "or",
    "dhanyavaad": "thank you", "shukriya": "thank you",
    "video": "video", "problem": "problem", "issue": "issue",
}

# ═══════════════════════════════════════════════════════════════════════════════
# LANGUAGE → DICTIONARIES MAP
# ═══════════════════════════════════════════════════════════════════════════════

_LANG_DATA: Dict[str, Tuple[Dict[str, str], Dict[str, str]]] = {
    "kn": (_KN_PHRASES, _KN_WORDS),
    "ta": (_TA_PHRASES, _TA_WORDS),
    "te": (_TE_PHRASES, _TE_WORDS),
    "hi": (_HI_PHRASES, _HI_WORDS),
}


def translate_romanized(text: str, lang_code: str) -> Optional[str]:
    """Translate romanized Indian language text to English.

    Uses phrase-first, then word-by-word dictionary lookup.

    Parameters
    ----------
    text : str
        Romanized text (Latin script).
    lang_code : str
        Detected language code ('kn', 'ta', 'te', 'hi').

    Returns
    -------
    str or None
        English translation, or None if the language isn't supported
        or no words were translated.
    """
    if lang_code not in _LANG_DATA:
        return None

    phrases_dict, words_dict = _LANG_DATA[lang_code]
    lower = text.lower().strip()
    original_word_count = len(lower.split())

    # Step 1: Replace phrases (longest first) and count original words covered
    sorted_phrases = sorted(phrases_dict.keys(), key=len, reverse=True)
    replaced = lower
    phrase_words_covered = 0
    for phrase in sorted_phrases:
        if phrase in replaced:
            # Count how many original words this phrase covers
            phrase_words_covered += len(phrase.split())
            replaced = replaced.replace(phrase, phrases_dict[phrase])

    # Step 2: Word-by-word replacement for remaining words
    words = replaced.split()
    translated_words: List[str] = []
    word_translated_count = 0

    for word in words:
        # Clean punctuation for lookup but preserve it
        clean = re.sub(r'[^\w]', '', word.lower())
        if clean in words_dict:
            translated_words.append(words_dict[clean])
            word_translated_count += 1
        elif clean in phrases_dict:
            translated_words.append(phrases_dict[clean])
            word_translated_count += 1
        else:
            # Keep original word (might be an English word mixed in)
            translated_words.append(word)

    result = " ".join(translated_words)

    # Calculate ratio based on original words covered by phrases + word matches
    if original_word_count == 0:
        return None

    total_covered = phrase_words_covered + word_translated_count
    translation_ratio = total_covered / original_word_count
    if translation_ratio >= 0.15:  # At least 15% of original words translated
        # Capitalize first letter
        return result[0].upper() + result[1:] if result else result

    return None


def translate_romanized_auto(text: str) -> Optional[Tuple[str, str]]:
    """Auto-detect romanized language and translate to English.

    Tries all supported languages and returns the best translation.

    Parameters
    ----------
    text : str
        Romanized text.

    Returns
    -------
    tuple of (str, str) or None
        ``(translated_text, lang_code)`` or None if not romanized.
    """
    from intelligence.romanized_detector import detect_romanized_language

    lang = detect_romanized_language(text)
    if not lang:
        return None

    translation = translate_romanized(text, lang)
    if translation:
        return (translation, lang)

    # Try other languages as fallback
    for fallback_lang in _LANG_DATA:
        if fallback_lang == lang:
            continue
        translation = translate_romanized(text, fallback_lang)
        if translation:
            return (translation, fallback_lang)

    return None
