// A safe parser for one-unknown linear equations. No eval, exact fractions.
// Port of src/atlas/checker/expr.py; netlify/test/parity.json holds the Python answers.

const MAX_LENGTH = 100;
const TOKEN = /\s*(\d+|[a-z]|[-+*/()])/y;

/** The line is outside what can be checked; it is not marked right or wrong. */
export class Unsupported extends Error {}

const gcd = (a, b) => {
  a = a < 0n ? -a : a;
  b = b < 0n ? -b : b;
  while (b) [a, b] = [b, a % b];
  return a;
};

export class Fraction {
  constructor(n, d = 1n) {
    if (d < 0n) [n, d] = [-n, -d];
    const g = gcd(n, d) || 1n;
    this.n = n / g;
    this.d = d / g;
  }
  static of(n) {
    return new Fraction(BigInt(n));
  }
  add(o) {
    return new Fraction(this.n * o.d + o.n * this.d, this.d * o.d);
  }
  sub(o) {
    return new Fraction(this.n * o.d - o.n * this.d, this.d * o.d);
  }
  mul(o) {
    return new Fraction(this.n * o.n, this.d * o.d);
  }
  div(o) {
    return new Fraction(this.n * o.d, this.d * o.n);
  }
  isZero() {
    return this.n === 0n;
  }
  equals(o) {
    return this.n === o.n && this.d === o.d;
  }
  toString() {
    return this.d === 1n ? `${this.n}` : `${this.n}/${this.d}`;
  }
}

const ZERO = Fraction.of(0);
const ONE = Fraction.of(1);
const MINUS_ONE = Fraction.of(-1);

export class Linear {
  constructor(slope, constant) {
    this.slope = slope;
    this.constant = constant;
  }
  add(o) {
    return new Linear(this.slope.add(o.slope), this.constant.add(o.constant));
  }
  scale(k) {
    return new Linear(this.slope.mul(k), this.constant.mul(k));
  }
  mul(o) {
    if (!this.slope.isZero() && !o.slope.isZero()) {
      throw new Unsupported("this has x times x, which I cannot check yet");
    }
    return this.slope.isZero() ? o.scale(this.constant) : this.scale(o.constant);
  }
  equals(o) {
    return this.slope.equals(o.slope) && this.constant.equals(o.constant);
  }
}

const isLetter = (t) => t.length === 1 && t >= "a" && t <= "z";
const isDigits = (t) => t !== "" && /^\d+$/.test(t);

class Parser {
  constructor(text) {
    this.tokens = [];
    this.letters = new Set();
    this.i = 0;
    text = text.trim();
    let position = 0;
    while (position < text.length) {
      TOKEN.lastIndex = position;
      const match = TOKEN.exec(text);
      if (!match) throw new Unsupported(`I cannot read '${text[position]}'`);
      this.tokens.push(match[1]);
      position = TOKEN.lastIndex;
    }
  }
  peek() {
    return this.i < this.tokens.length ? this.tokens[this.i] : "";
  }
  take() {
    const token = this.peek();
    this.i += 1;
    return token;
  }
  expression() {
    let total = this.term();
    while (this.peek() === "+" || this.peek() === "-") {
      const sign = this.take() === "+" ? ONE : MINUS_ONE;
      total = total.add(this.term().scale(sign));
    }
    return total;
  }
  term() {
    let value = this.factor();
    for (;;) {
      const token = this.peek();
      if (token === "*") {
        this.take();
        value = value.mul(this.factor());
      } else if (token === "/") {
        this.take();
        const divisor = this.factor();
        if (!divisor.slope.isZero()) throw new Unsupported("x in a denominator is not supported yet");
        if (divisor.constant.isZero()) throw new Unsupported("you cannot divide by zero");
        value = value.scale(ONE.div(divisor.constant));
      } else if (token === "(" || isLetter(token)) {
        value = value.mul(this.factor()); // implicit multiplication: 3x, 2(x+1)
      } else {
        return value;
      }
    }
  }
  factor() {
    const token = this.take();
    if (token === "-") return this.factor().scale(MINUS_ONE);
    if (token === "+") return this.factor();
    if (isDigits(token)) return new Linear(ZERO, Fraction.of(token));
    if (isLetter(token)) {
      this.letters.add(token);
      return new Linear(ONE, ZERO);
    }
    if (token === "(") {
      const inside = this.expression();
      if (this.take() !== ")") throw new Unsupported("a bracket is not closed");
      return inside;
    }
    throw new Unsupported("the line ends too soon or has two signs in the wrong place");
  }
}

export class Equation {
  constructor(left, right, letter) {
    this.left = left;
    this.right = right;
    this.letter = letter;
  }
  /** A fraction, or the words "every number" or "no solution". Compare with sameSolution. */
  solution() {
    const slope = this.left.slope.sub(this.right.slope);
    const constant = this.right.constant.sub(this.left.constant);
    if (!slope.isZero()) return constant.div(slope);
    return constant.isZero() ? "every number" : "no solution";
  }
}

export function sameSolution(a, b) {
  if (typeof a === "string" || typeof b === "string") return a === b;
  return a.equals(b);
}

export function parse(text) {
  if (text.length > MAX_LENGTH) throw new Unsupported("that line is too long");
  if (text.split("=").length - 1 !== 1) throw new Unsupported("write one equals sign on each line");
  const sides = [];
  const letters = new Set();
  for (const part of text.split("=")) {
    const parser = new Parser(part.toLowerCase());
    sides.push(parser.expression());
    if (parser.peek()) throw new Unsupported(`I did not expect '${parser.peek()}'`);
    for (const letter of parser.letters) letters.add(letter);
  }
  if (letters.size > 1) throw new Unsupported("use only one unknown letter");
  return new Equation(sides[0], sides[1], letters.size ? [...letters][0] : null);
}
