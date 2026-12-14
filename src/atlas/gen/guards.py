"""Two safety guards: spot prompt injection, and remove personal details."""

import re

INJECTION = re.compile(
    r"ignore (all |the |your )*(previous |above )?(instructions|rules)|system prompt|"
    r"you are now|pretend to be|jailbreak",
    re.I,
)
PERSONAL = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "phone": re.compile(r"(?<!\d)(\+?\d[\d -]{8,}\d)(?!\d)"),
}


def is_injection(text: str) -> bool:
    return bool(INJECTION.search(text))


def redact(text: str) -> str:
    for name, pattern in PERSONAL.items():
        text = pattern.sub(f"[{name}]", text)
    return text
