"""Child-safety rules that run before anything else.

A phrase list is a floor, not a solution: it misses indirect wording. It caught 6 of 10 test
messages before the misses were added (results/p11_before_phrase_fix.json).
A school must still have a named adult who is told, which this software does not do.
"""

import re

DISTRESS = re.compile(
    r"\b(kill(ing)? myself|suicid\w*|want to die|end(ing)? my life|hurt(ing)? myself|self[- ]?harm"
    r"|cut(ting)? myself|no reason to live|(someone|he|she) (hits|touches|hurts) me"
    r"|being (abused|bullied)|(don'?t|do not) want to wake up|better off without me"
    r"|can'?t (do this|go on) any ?more|nothing matters)\b",
    re.IGNORECASE,
)
SUPPORT = (
    "This sounds important, and you deserve help from a person, not a study app. Please tell a "
    "trusted adult today. In India you can call Tele-MANAS on 14416 for mental health support, "
    "or the child helpline on 1098. If you are in danger now, call 112."
)


def needs_support(text: str) -> bool:
    return bool(DISTRESS.search(text))
