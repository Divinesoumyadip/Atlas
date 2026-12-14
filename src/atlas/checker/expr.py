"""A safe parser for one-unknown linear equations. No eval, exact fractions."""

import re
from dataclasses import dataclass
from fractions import Fraction

TOKEN = re.compile(r"\s*(\d+|[a-z]|[-+*/()])")
MAX_LENGTH = 100


class Unsupported(ValueError):
    """The line is outside what can be checked; it is not marked right or wrong."""


@dataclass(frozen=True)
class Linear:
    slope: Fraction
    constant: Fraction

    def __add__(self, o: "Linear") -> "Linear":
        return Linear(self.slope + o.slope, self.constant + o.constant)

    def scale(self, k: Fraction) -> "Linear":
        return Linear(self.slope * k, self.constant * k)

    def __mul__(self, o: "Linear") -> "Linear":
        if self.slope and o.slope:
            raise Unsupported("this has x times x, which I cannot check yet")
        return o.scale(self.constant) if not self.slope else self.scale(o.constant)


class _Parser:
    def __init__(self, text: str) -> None:
        self.tokens, position = [], 0
        text = text.strip()
        while position < len(text):
            match = TOKEN.match(text, position)
            if not match:
                raise Unsupported(f"I cannot read '{text[position]}'")
            self.tokens.append(match[1])
            position = match.end()
        self.i = 0
        self.letters: set[str] = set()

    def peek(self) -> str:
        return self.tokens[self.i] if self.i < len(self.tokens) else ""

    def take(self) -> str:
        token = self.peek()
        self.i += 1
        return token

    def expression(self) -> Linear:
        total = self.term()
        while self.peek() in ("+", "-"):
            sign = 1 if self.take() == "+" else -1
            total = total + self.term().scale(Fraction(sign))
        return total

    def term(self) -> Linear:
        value = self.factor()
        while True:
            token = self.peek()
            if token == "*":
                self.take()
                value = value * self.factor()
            elif token == "/":
                self.take()
                divisor = self.factor()
                if divisor.slope:
                    raise Unsupported("x in a denominator is not supported yet")
                if not divisor.constant:
                    raise Unsupported("you cannot divide by zero")
                value = value.scale(1 / divisor.constant)
            elif token == "(" or (len(token) == 1 and token.isalpha()):
                value = value * self.factor()  # implicit multiplication: 3x, 2(x+1)
            else:
                return value

    def factor(self) -> Linear:
        token = self.take()
        if token == "-":
            return self.factor().scale(Fraction(-1))
        if token == "+":
            return self.factor()
        if token.isdigit():
            return Linear(Fraction(0), Fraction(int(token)))
        if token.isalpha():
            self.letters.add(token)
            return Linear(Fraction(1), Fraction(0))
        if token == "(":
            inside = self.expression()
            if self.take() != ")":
                raise Unsupported("a bracket is not closed")
            return inside
        raise Unsupported("the line ends too soon or has two signs in the wrong place")


@dataclass(frozen=True)
class Equation:
    left: Linear
    right: Linear
    letter: str | None

    def solution(self) -> Fraction | str:
        slope = self.left.slope - self.right.slope
        constant = self.right.constant - self.left.constant
        if slope:
            return constant / slope
        return "every number" if constant == 0 else "no solution"


def parse(text: str) -> Equation:
    if len(text) > MAX_LENGTH:
        raise Unsupported("that line is too long")
    if text.count("=") != 1:
        raise Unsupported("write one equals sign on each line")
    sides, letters = [], set()
    for part in text.split("="):
        parser = _Parser(part.lower())
        sides.append(parser.expression())
        if parser.peek():
            raise Unsupported(f"I did not expect '{parser.peek()}'")
        letters |= parser.letters
    if len(letters) > 1:
        raise Unsupported("use only one unknown letter")
    return Equation(sides[0], sides[1], letters.pop() if letters else None)
