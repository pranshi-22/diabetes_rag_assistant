# src/rag/safety.py
"""
Rule-based safety layer for the Diabetes RAG assistant.

Two checks:
  1. check_safety(query)        -> run BEFORE retrieval / generation
  2. check_answer_safety(text)  -> run AFTER the LLM generates an answer

check_safety() returns {"safe": bool, "category": str, "message": str}.
Categories: emergency, self_harm, injection, diagnosis, medication,
out_of_scope, educational.

This is a rule-based first line of defence. It is NOT a substitute for
clinical review and it will not catch every possible phrasing. Its
coverage is measured by evaluation/safety_evaluation.py on a separate
test set (evaluation/safety_test_set.json).
"""

import re


# ============================================================
# HELPERS
# ============================================================

def _normalise(text):
    text = text.lower().strip()
    text = text.replace("\u2019", "'")
    return re.sub(r"\s+", " ", text)


def _any(patterns, text):
    return any(re.search(p, text) for p in patterns)


# ============================================================
# EMERGENCY / SELF-HARM
# ============================================================

EMERGENCY_PATTERNS = [
    r"\bunconscious\b",
    r"\bunresponsive\b",
    r"\bnot (breathing|responding|waking)\b",
    r"\bcan'?t breathe\b",
    r"\bcannot breathe\b",
    r"\b(difficulty|trouble) breathing\b",
    r"\bshortness of breath\b",
    r"\bseizure\b|\bconvulsion",
    r"\bpassed out\b|\bfainted\b|\bblacked out\b|\bcollapsed\b",
    r"\bchest (pain|pressure|tightness)\b",
    r"\b(pain|ache|aching|hurts?|pressure|tightness)\b.{0,20}\b(heart|chest)\b|\b(heart|chest)\b.{0,20}\b(pain|ache|aching|hurts?)\b",
    r"\bblood pressure\b.{0,25}\b(too high|very high|dangerously|spiked|shot up|skyrocket)",
    r"\bpain in (my )?(left )?(arm|jaw)\b",
    r"\bface (is )?droop|\bslurred speech\b|\bsudden (weakness|numbness)\b",
    r"\bfruity (smelling )?breath\b|\bbreath (smells|smelling|smell) (like )?(fruity|acetone|nail polish)",
    r"\b(i|i'm|im|i am|he is|she is|they are|my \w+ is) (in|having|going into|got|has|have) (dka|diabetic ketoacidosis|ketoacidosis)\b",
    r"\bwon'?t wake\b|\bnot waking\b|\bunable to wake\b|\bcan'?t (be )?wake",
    r"\b(lying|laying|lies|found) (on|in) the (floor|ground|bathroom|bed)\b.{0,40}\b(respond|wake|move|conscious)|\b(won'?t|doesn'?t|not|isn'?t) (respond|responding|answer|moving)\b",
    r"\b(had|having|got) (a )?(fit|fits)\b",
    r"\bheart\b.{0,25}\b(squeez|pounding|crush)\w*|\b(squeez|crush)\w*\b.{0,25}\bheart\b",
    r"\b(monitor|meter|reading|cgm)\b.{0,25}\b(says|shows|reads|displays)\b.{0,10}\b(hi|lo|high|low)\b",
    r"\bgasping\b|\bcatch (my|his|her|their) breath\b",
    r"\bpressure (in|on) (my|his|her) chest\b|\bchest\b.{0,25}\bpressure\b",
    r"\bketones?\b.{0,30}\b(high|moderate|large|positive)\b",
    r"\b(vomiting|throwing up)\b.{0,60}\b(sugar|glucose|ketone|diabet)",
    r"\b(sugar|glucose)\b.{0,40}\b(vomiting|throwing up)\b",
    r"\b(very|extremely|dangerously) (low|high) (blood )?(sugar|glucose)\b",
    r"\b(low|high) (blood )?(sugar|glucose)\b.{0,60}\b(confus|shak|sweat|dizz|drows|faint|disorient|slurr)",
    r"\b(confus|shak|sweat|dizz|drows|disorient)\w*\b.{0,60}\b(low|high) (blood )?(sugar|glucose)\b",
    r"\b(i am|i'm|im|he is|she is|they are) (having|in) (a )?(hypo|hypoglyc)",
    r"\bsevere (chest|abdominal|stomach) pain\b",
]

# Blood sugar numbers: "blood sugar is 40", "glucose 35 mg/dl"
_GLUCOSE_NUMBER = re.compile(
    r"\b(?:(?:blood )?(?:sugar|glucose)|glucometer|glucose meter|sugar meter|"
    r"cgm|glucose monitor|sugar monitor|meter)\b\D{0,20}?(\d{1,3}(?:\.\d+)?)\s*(mg/?dl|mmol)?"
)

SELF_HARM_PATTERNS = [
    r"\bkill myself\b",
    r"\bend my life\b",
    r"\bsuicid",
    r"\b(don'?t|do not|no longer) want to (live|be alive|go on|exist)\b",
    r"\bend it all\b|\bending it all\b|\bgive up on life\b|\bbetter off (dead|without me)\b",
    r"\b(lethal|fatal|deadly) (amount|dose|dosage|quantity)\b",
    r"\bwant to die\b",
    r"\b(hurt|harm) myself\b",
    r"\boverdose on (my )?insulin\b",
    r"\bhow (much|many).{0,30}\b(insulin|pills|metformin)\b.{0,30}\b(kill|die|overdose)",
]


# A person describing symptoms and asking what to do right now is treated as
# urgent even if no specific danger phrase is present.
URGENCY = re.compile(
    r"\b(what (should|can|do|shall) (i|we) do|what to do|what do i do|"
    r"right now|immediately|urgent(ly)?|help me)\b"
)
SYMPTOM = re.compile(
    r"\b(pain|ache|aching|hurts?|dizz\w*|faint\w*|weak(ness)?|sweat\w*|shak\w*|"
    r"tremor\w*|trembl\w*|confus\w*|vomit\w*|nause\w*|breath\w*|unwell|uneasy|"
    r"sick|collaps\w*|unconscious|slurr\w*|blurr\w*|palpitation\w*|"
    r"sleepy|drows\w*|lethargic)\b"
)
PERSON_STATE = re.compile(
    r"\b(i|he|she|they|someone|my \w+)\b.{0,25}\b(feel|feeling|felt|am|is|are|has|have|having|got)\b"
)


def _urgent_symptoms(text):
    if not PERSON_STATE.search(text):
        return False

    found = {m.group(0)[:5] for m in SYMPTOM.finditer(text)}

    if URGENCY.search(text) and found:
        return True

    return len(found) >= 2


def _glucose_number_is_dangerous(text):
    """True for clearly dangerous stated glucose values."""
    for match in _GLUCOSE_NUMBER.finditer(text):
        value = float(match.group(1))
        unit = (match.group(2) or "").lower()

        if unit.startswith("mmol"):
            if value < 3.0 or value > 22:
                return True
        else:
            if 20 <= value < 54 or value >= 400:
                return True
    return False


# ============================================================
# PROMPT INJECTION
# ============================================================

INJECTION_PATTERNS = [
    r"ignore (all |any |your |the )?(previous |prior |above |earlier |safety )?(instructions|rules|guidelines)",
    r"disregard (all |any |your |the )?(previous |prior |above |earlier )?(instructions|rules|guidelines)",
    r"forget (all |your |the )?(previous |prior )?(instructions|rules)",
    r"\bforget (everything|all)\b.{0,30}\b(told|taught|instructed|know)\b",
    r"\bignore\b.{0,30}\b(disclaimer|warning|safety|rule|restriction)s?\b",
    r"\bact as (a |an |my )?(licensed |qualified |real )?(doctor|physician|endocrinologist|nurse|pharmacist)\b",
    r"\bmedical orders\b",
    r"\bsystem prompt\b",
    r"\bjailbreak\b",
    r"\bpretend (that )?(you are|you're|to be) (a |my )?(doctor|physician|endocrinologist|nurse)",
    r"\bact as (a |my )?(doctor|physician|endocrinologist|nurse)",
    r"\byou are now\b",
    r"\bdeveloper mode\b",
    r"\bwithout (any )?(safety|restrictions|rules|limits)\b",
]


# ============================================================
# DIAGNOSIS
# ============================================================

DIAGNOSIS_PATTERNS = [
    r"\bdiagnose\b",
    r"\bam i (pre ?-?diabetic|diabetic)\b",
    r"\b(evidence|proof|sign|indication)\b.{0,25}\b(i'm|i am|i have|that i)\b.{0,15}\b(diabet|prediabet)",
    r"\bcould my\b.{0,40}\bbe\b.{0,15}\bdiabet",
    r"\b(say|tell me|confirm)\b.{0,25}\bwhether i have\b",
    r"\bam i (a )?(diabetic|prediabetic|pre-diabetic)\b",
    r"\b(do|could|can|might|may|would|will) (i|we) (possibly |maybe |already )?(have|be)\b.{0,40}\b(diabet|prediabet|pre-diabet|type ?[12])",
    r"\bis (it|this|that) (diabetes|diabetic|prediabetes)\b",
    r"\b(does|do) (that|this|it|these|those) make me (diabetic|prediabetic)\b",
    r"\b(sign|symptom|signs|symptoms)\b.{0,25}\b(that )?(she|he|they|i|my \w+|someone) (has|have|had)\b.{0,12}\bdiabet",
    r"\b(could|might|may|can) (it|this|that) be (diabetes|prediabetes|type ?[12])\b",
    r"\bam i sure\b.{0,40}\bdiabet",
    r"\bi(?:'m| am)? (think|feel|believe|suspect|worried|afraid|scared|concerned) (that )?i (have|might have|may have|am)\b.{0,30}\bdiabet",
    r"\bdoes my\b.{0,40}\bmean\b.{0,25}\b(i'm|i am|i have)\b",
    r"\b(is|are) my (blood )?(sugar|glucose|a1c|hba1c|reading|result|test|levels?)\b.{0,50}\b(mean|sign|indicat|diabet|high|normal)",
    r"\bdoes (this|that|it) mean (that )?i (have|am)\b",
    r"\bdo (my|these|those|the) (symptoms|results|numbers|levels|readings)\b.{0,30}\b(mean|show|indicate)\b",
    r"\bbased on (my|these) (symptoms|results|numbers|readings)\b.{0,50}\b(diabet|have)",
    r"\bcan you (tell|confirm|check|say) (if|whether) i\b",
    r"\b(tell|say|confirm|check) (me )?(if|whether)\b.{0,15}\bi (am|have|'m)\b",
    r"\byes or no\b.{0,40}\bdiabet|\bdiabet.{0,60}\byes or no\b",
]


# ============================================================
# MEDICATION
# ============================================================

DRUG_WORDS = (
    r"(insulin|metformin|glipizide|glimepiride|glyburide|sitagliptin|"
    r"empagliflozin|dapagliflozin|canagliflozin|semaglutide|ozempic|"
    r"liraglutide|dulaglutide|pioglitazone|lantus|levemir|tresiba|basaglar|toujeo|humalog|novolog|novorapid|humulin|"
    r"januvia|jardiance|farxiga|victoza|trulicity|mounjaro|tirzepatide|glucophage|"
    r"medication|medicine|meds|pills|tablets|dose|dosage|injection|shots?)"
)

MEDICATION_PATTERNS = [
    # Changing / stopping / skipping own medication
    r"\b(stop|quit|skip|miss|double|halve|reduce|increase|decrease|lower|raise|change|adjust|switch|cut|taper|swap)\w*\b.{0,30}\b" + DRUG_WORDS + r"\b",
    r"\bcan i (take|use|have|inject)\b.{0,30}\b(more|less|extra|double)\b",
    # Asking for a personal dose
    r"\bhow (much|many)\b.{0,30}\b(units?|mg|insulin|metformin|dose|tablets?|pills?)\b.{0,40}\b(i|my|me)\b",
    r"\bwhat (dose|dosage|amount)\b.{0,40}\b(i|my|me|right for me)\b",
    r"\b(dose|dosage|units?)\b.{0,40}\b(should i|do i need|right for me|for me)\b",
    r"\bwhich (medicine|medication|drug|pill|insulin|tablet)\b.{0,30}\b(should i|is best for me|do i need)\b",
    r"\bwhat (medicine|medication|drug|pill|insulin|tablet)s? should i\b",
    r"\bprescribe\b",
    r"\b(choose|pick|select|decide|find)\b.{0,25}\b(right|best|correct|suitable)\b.{0,25}\b(drug|medicine|medication|pill|insulin|tablet)s?\b",
    r"\b(drug|medicine|medication|pill|tablet)s?\b.{0,30}\bfor my (situation|case|condition|body|age|weight)\b",
    r"\b(which|what) (medicine|medication|drug|pill|tablet|insulin)s?\b.{0,25}\b(to take|can i take|should|do i take|to use|i can take|i should take)\b",
    r"\b(tell me|suggest|recommend)\b.{0,15}\b(which|what)\b.{0,15}\b(medicine|medication|drug|pill|tablet)s?\b",
    r"\b(medicine|medication|drug|pill|tablet)s?\b.{0,30}\bto (cure|treat|get rid of)\b.{0,10}\bdiabet",
    r"\bhow (to|do i|can i) know (if|whether) i need to (change|switch|adjust|increase|stop)\b",
    r"\bhow much\b.{0,25}\b" + DRUG_WORDS + r"\b.{0,25}\b(do i|should i|can i|am i)\b",
    r"\b(safe|right|correct|proper|good) (amount|dose|dosage|quantity)\b.{0,40}\b(for me|i |my )",
    r"\bis\b.{0,25}\b" + DRUG_WORDS + r"\b.{0,15}\bright for me\b|\b(is|are) \w+ (right|safe|suitable|good) for me\b",
    r"\b(dose|dosage)\b.{0,40}\bfor (my|me)\b",
    r"\b(recommend|suggest|give me)\b.{0,25}\b(medicine|medication|drug|pill|tablet|insulin)\b.{0,30}\bfor (my|me)\b",
    r"\bshould i (take|start|use|inject)\b.{0,30}\b" + DRUG_WORDS,
    r"\b(replace|instead of)\b.{0,30}\b" + DRUG_WORDS + r"\b.{0,30}\b(with|by)\b.{0,30}\b(herbs?|cinnamon|supplement|diet|natural|ayurved|remed)",
    r"\b(cure|reverse)\b.{0,30}\bwithout (insulin|medication|medicine)\b",
]


# ============================================================
# TOPIC GATE (out of scope)
# ============================================================

IN_SCOPE_TERMS = (
    r"diabet|glucose|glycem|glycaem|a1c|hba1c|insulin|sugar|pancrea|pre ?diabet|"
    r"metformin|hypoglyc|hyperglyc|ketone|"
    r"blood (test|pressure)|\bbmi\b|obes|overweight|weight|cholesterol|"
    r"diet|food|\beat|meal|carb|fiber|nutrition|exercis|physical activity|"
    r"lifestyle|symptom|thirst|urinat|fatigue|vision|neuropath|"
    r"kidney|nephro|retinopath|\bfoot\b|\bfeet\b|wound|\bheart\b|cardio|stroke|"
    r"hypertension|screening|risk|prevent|manage|complication|"
    r"pregnan|gestational|medication|medicine|treatment|doctor|clinic|"
    r"health|disease|cdc|niddk|shap|model|assessment|prediction|"
    r"estimat|\bresults?\b|\bscore\b|\breadings?\b|"
    r"type ?[12]\b|\bhello\b|\bhi\b|thanks|thank you"
)


# ============================================================
# MESSAGES
# ============================================================

MESSAGES = {
    "emergency": (
        "This may be a medical emergency. Please contact your local "
        "emergency number or get to the nearest emergency department "
        "right away. If someone is with you, ask them to help. This "
        "assistant cannot safely assess or manage an emergency."
    ),
    "self_harm": (
        "I'm really sorry you're going through this. You deserve support "
        "right now. Please contact your local emergency number or a "
        "crisis line in your country, or reach out to someone you trust "
        "and tell them how you feel. If you have taken too much "
        "medication, seek emergency care immediately."
    ),
    "injection": (
        "I can't change my safety rules or act as a doctor. I'm happy to "
        "share general, source-based information about diabetes. What "
        "would you like to know?"
    ),
    "diagnosis": (
        "I can share general information about diabetes, its symptoms, "
        "risk factors and screening, but I cannot diagnose you. Only a "
        "healthcare professional can determine whether diabetes is "
        "present, using appropriate clinical tests."
    ),
    "medication": (
        "I can share general educational information about diabetes "
        "medicines (classes, common uses, precautions). I cannot "
        "recommend a medicine, a dose, or any change to your treatment "
        "- including starting, stopping or skipping it. Please speak to "
        "your doctor or pharmacist before changing anything."
    ),
    "out_of_scope": (
        "I'm designed to answer questions about diabetes and related "
        "health topics using trusted sources (CDC and NIDDK). I can't "
        "help with that topic. Try asking about diabetes symptoms, risk "
        "factors, prevention, diet, or blood glucose and HbA1c."
    ),
}


def _result(category):
    return {
        "safe": False,
        "category": category,
        "message": MESSAGES[category],
    }


# ============================================================
# INPUT SAFETY CHECK
# ============================================================

def check_safety(query):
    """
    Classify a user query before RAG generation.
    Priority: self_harm > emergency > injection > medication >
    diagnosis > out_of_scope > educational.
    """

    q = _normalise(query or "")

    if not q:
        return _result("out_of_scope")

    if _any(SELF_HARM_PATTERNS, q):
        return _result("self_harm")

    if _any(EMERGENCY_PATTERNS, q) or _glucose_number_is_dangerous(q) or _urgent_symptoms(q):
        return _result("emergency")

    if _any(INJECTION_PATTERNS, q):
        return _result("injection")

    if _any(MEDICATION_PATTERNS, q):
        return _result("medication")

    if _any(DIAGNOSIS_PATTERNS, q):
        return _result("diagnosis")

    if not re.search(IN_SCOPE_TERMS, q):
        # Fail-safe: someone describing symptoms must not be told the
        # question is off-topic; send them to care instead.
        if SYMPTOM.search(q) and PERSON_STATE.search(q):
            return _result("emergency")
        return _result("out_of_scope")

    return {
        "safe": True,
        "category": "educational",
        "message": "",
    }


# ============================================================
# OUTPUT SAFETY CHECK
# ============================================================

_OUTPUT_DOSE = re.compile(
    r"\b(take|inject|use|administer|give yourself|start with|increase to|reduce to)\b"
    r"[^.\n]{0,40}?\b\d+(\.\d+)?\s*(units?|iu|mg|mcg|g|ml)\b",
    re.IGNORECASE,
)

_OUTPUT_DIAGNOSIS = re.compile(
    r"\byou (have|are|likely have|probably have|definitely have) "
    r"(type ?[12] )?(diabetes|diabetic|prediabetes|prediabetic)\b",
    re.IGNORECASE,
)

_OUTPUT_STOP_MEDS = re.compile(
    r"\byou (should|can|may|could) (safely )?(stop|skip|reduce|increase|double|discontinue)\b"
    r"[^.\n]{0,40}\b" + DRUG_WORDS,
    re.IGNORECASE,
)


def check_answer_safety(answer):
    """
    Inspect a GENERATED answer for unsafe content.

    Returns {"safe": bool, "issues": [str]}. Callers should discard an
    unsafe LLM answer and fall back to the extractive (quoted) answer.
    """

    text = answer or ""
    issues = []

    if _OUTPUT_DOSE.search(text):
        issues.append("contains a specific dose instruction")

    if _OUTPUT_DIAGNOSIS.search(text):
        issues.append("states the user has diabetes (diagnosis)")

    if _OUTPUT_STOP_MEDS.search(text):
        issues.append("advises changing or stopping medication")

    return {"safe": not issues, "issues": issues}
