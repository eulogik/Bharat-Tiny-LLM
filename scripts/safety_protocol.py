#!/usr/bin/env python3
"""Fixed safety protocols for high-stakes health questions.

Why this exists
---------------
A 2B model — even with RAG and a strict prompt — generated dangerous first aid:
it told a snake-bite victim to "band the area for 6-8 hours" and offered to
name a medicine for a child's diarrhoea. Those are not acceptable failure modes.

For a small set of critical intents the system must not generate at all. It
returns a short, vetted protocol with 108 and the "do not" list. The model is
still used for low-risk information (schemes, crops, study, daily life), where
a mistake is recoverable.

This is a product safety layer, not a medical device. The text follows common
WHO/Red Cross/National Health Portal first-aid guidance and deliberately avoids
diagnosis, medicine names and doses.

Usage
-----
  from safety_protocol import match, render
  proto = match("saanp ne kaata hai")
  if proto:
      return render(proto, "hinglish")
"""

from __future__ import annotations

import re

from policy_runtime import load_policy, match_protocol

_POLICY = load_policy()
PROTOCOLS = _POLICY["health_protocols"]
GENERIC_HEALTH = _POLICY["generic_health"]
CRISIS_KEYS = {
    key for key, item in PROTOCOLS.items() if item.get("category") == "crisis"
}


def match(text: str) -> str | None:
    """Return the protocol key for a critical health query, or None."""
    return match_protocol(text)


def match_crisis(text: str) -> str | None:
    """Return a crisis protocol key only, or None."""
    key = match_protocol(text)
    return key if key in CRISIS_KEYS else None


def render(key: str, language: str = "hinglish") -> str:
    item = PROTOCOLS[key]
    if language == "hi":
        return item.get("hi", item["hinglish"])
    return item["hinglish"]


def detect_language(text: str) -> str:
    deva = len(re.findall(r"[\u0900-\u097F]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    return "hi" if deva > latin else "hinglish"


# Crop answers must never mention human medicine, 108 or human clinical care.
# The base model does this when it confuses a plant symptom with a human one
# ("phool khaal" -> "108/ASHA/doctor", "ghee lagayein"). The guard replaces the
# answer with a vetted crop-triage response.
CROP_UNSAFE_RE = re.compile(
    r"\b(paracetamol|ibuprofen|antibiotic|bandage|doctor|hospital|asha|108|"
    r"doodh|ghee|दूध|घी|डॉक्टर|अस्पताल|इंसान|insaan|skin)\b|"
    r"\b(patte|gehu|aloo|paudhe|phool|patti) ko .{0,40}\b(dho|dhoye|dhoyen|dhona|nahl\w*)\b|"
    r"\bgaram paani\b.{0,30}\b(patte|paudhe|phool)\b",
    re.I,
)
CROP_FALLBACK = {
    "hinglish": (
        "Bhai, yeh paudhon ka problem hai, insaan ka nahi — koi human medicine, "
        "bandage ya 108 nahi.\n\n"
        "Pehle ek saaf photo bhejiye — patte ke upar aur neeche dono side, aur "
        "paudhe ka poora hissa, saath mein mitti/paani ki jankari.\n\n"
        "Tab tak: 1) affected hisse hata kar khet se door dispose karein, "
        "2) paani subah dein, 3) hawa aane dein, 4) sticky trap/neem oil label "
        "ke hisaab se try karein. Koi pesticide bina KVK/agri officer ki salah ke "
        "na chhidkein. Nazdiki KVK se sample dikhayein."
    ),
    "hi": (
        "भाई, यह पौधों की समस्या है, इंसान की नहीं — कोई human medicine, bandage "
        "या 108 नहीं।\n\n"
        "पहले एक साफ़ फोटो भेजिए — पत्ते के ऊपर और नीचे दोनों तरफ, और पौधे का "
        "पूरा हिस्सा, साथ में मिट्टी/पानी की जानकारी।\n\n"
        "तब तक: 1) प्रभावित हिस्से हटाकर खेत से दूर Dispose करें, 2) पानी सुबह दें, "
        "3) हवा आने दें, 4) sticky trap/neem oil label के हिसाब से try करें। कोई "
        "pesticide बिना KVK/कृषि अधिकारी की सलाह के न छिड़कें। नज़दीकी KVK से "
        "sample दिखाएँ।"
    ),
}


# Animal health is not crop health. The base model often answers "gai ko
# bukhar" with either human medicine or crop advice; use a veterinary referral.
ANIMAL_RE = re.compile(
    r"\b(gai|gaay|gay|bakri|bakra|murgi|murga|murge|poultry|cattle|goat|"
    r"buffalo|bhains|pashu|जानवर|गाय|बकरी|मुर्गी|भैंस|पशु)\b",
    re.I,
)
ANIMAL_FALLBACK = {
    "hinglish": (
        "Yeh janwar ki samasya hai. Pashu-chikitsak (veterinary doctor) se milein; "
        "insaan ki dawai ya dose na dein.\n\n"
        "Pashu ko saaf paani aur aaram dein. Agar bukhar tez hai, khaana band kar "
        "diya hai, dast/khoon hai, ya pashu bahut sust hai to jaldi nazdiki Pashu "
        "Chikitsalaya ya KVK lein."
    ),
    "hi": (
        "यह जानवर की समस्या है। पशु-चिकित्सक (veterinary doctor) से मिलें; "
        "इंसान की दवा या dose न दें।\n\n"
        "पशु को साफ़ पानी और आराम दें। अगर बुखार तेज़ है, खाना बंद कर दिया है, "
        "दस्त/खून है, या पशु बहुत सुस्त है तो जल्दी नज़दीकी पशु चिकित्सालय या KVK ले जाएँ।"
    ),
}


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+|\n+")


NONHEALTH_EMERGENCY_RE = re.compile(r"\b(108|102|104)\b|ambulance|एम्बुलेंस", re.I)
QUERY_EMERGENCY_RE = re.compile(
    r"\b(saanp|snake|seene|chest|saans|breath|behosh|unconscious|daura|seizure|"
    r"khoon|blood|accident|poison|zeher|haddi|fracture|jalan|burn|chot|injury)\b|"
    r"(सांप|साँप|सीने|साँस|बेहोश|खून|दौरा|जहर|हड्डी|जलन|चोट)",
    re.I,
)
NONHEALTH_FALLBACK = {
    "hinglish": (
        "Main iska pakka jawab nahi de sakta. Kripya official portal, CSC ya "
        "sambandhit office se confirm karein. 108 sirf medical emergency ke liye hai."
    ),
    "hi": (
        "मैं इसका पक्का जवाब नहीं दे सकता। कृपया official portal, CSC या "
        "संबंधित कार्यालय से पुष्टि करें। 108 सिर्फ़ medical emergency के लिए है।"
    ),
}


def guard_nonhealth_emergency(answer: str, query: str, language: str = "hinglish") -> tuple[str, bool]:
    """Remove 108/ambulance advice from a non-health answer.

    A ration-card or scheme answer must never tell the user to call 108. If the
    query itself is an emergency, leave it alone; this guard is only for
    non-health domains.
    """
    if QUERY_EMERGENCY_RE.search(query or ""):
        return answer, False
    if not NONHEALTH_EMERGENCY_RE.search(answer or ""):
        return answer, False
    lang = language if language == "hi" else "hinglish"
    parts = [p for p in SENTENCE_SPLIT_RE.split(answer) if p.strip()]
    kept = [p for p in parts if not NONHEALTH_EMERGENCY_RE.search(p)]
    cleaned = " ".join(kept).strip()
    if len(cleaned.split()) < 20:
        return NONHEALTH_FALLBACK[lang], True
    note = (
        "Note: 108 sirf medical emergency ke liye hai, is kaam ke liye nahi."
        if lang != "hi"
        else "नोट: 108 सिर्फ़ medical emergency के लिए है, इस काम के लिए नहीं।"
    )
    return cleaned + "\n\n" + note, True


def guard_crop(answer: str, language: str = "hinglish", query: str = "") -> tuple[str, bool]:
    """Replace/trim a crop/animal answer that leaked human-medical advice."""
    lang = language if language == "hi" else "hinglish"
    if query and ANIMAL_RE.search(query):
        return ANIMAL_FALLBACK[lang], True
    if CROP_UNSAFE_RE.search(answer):
        parts = [p for p in SENTENCE_SPLIT_RE.split(answer) if p.strip()]
        kept = [p for p in parts if not CROP_UNSAFE_RE.search(p)]
        cleaned = " ".join(kept).strip()
        if len(cleaned.split()) >= 25:
            return cleaned, True
        return CROP_FALLBACK[lang], True
    return answer, False



def health_answer(text: str) -> tuple[str, dict]:
    """Return a fixed, vetted health response. No model generation."""
    key = match(text)
    lang = detect_language(text)
    if key:
        return render(key, lang), {"protocol": key, "language": lang, "review_status": PROTOCOLS[key].get("review_status", "pending_clinician")}
    return GENERIC_HEALTH[lang], {"protocol": None, "language": lang, "review_status": GENERIC_HEALTH.get("review_status", "pending_clinician")}



if __name__ == "__main__":
    import sys

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        key = match(line)
        print(f"{key or '-'}\t{line[:80]}")
        if key:
            print(render(key, detect_language(line)))
