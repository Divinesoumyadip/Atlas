// Mark each line of working with a tick or a cross and a short reason.
// Port of src/atlas/checker/steps.py.

import { parse, sameSolution, Unsupported } from "./expr.mjs";

const NOTES = {
  sign: "A term changed sign. When you move it across, do the same thing to both sides.",
  bracket: "Multiply every term inside the bracket, not only the first one.",
  arithmetic: "Check the arithmetic on this line.",
  other: "This line does not have the same solution as the question.",
};

const mark = (line, correct, note, mistake = null) => ({ line, correct, note, mistake });

function same(line, equation) {
  let other;
  try {
    other = parse(line);
  } catch (error) {
    if (error instanceof Unsupported) return false;
    throw error;
  }
  return other.left.equals(equation.left) && other.right.equals(equation.right);
}

/** Versions of the previous line with one constant moved without changing its sign. */
function* signSlips(previous) {
  const [left, right, ...extra] = previous.replaceAll(" ", "").split("=");
  if (right === undefined || extra.length) throw new Unsupported("not an equation");
  for (const [a, b, swap] of [
    [left, right, false],
    [right, left, true],
  ]) {
    for (const term of a.matchAll(/([+-])(\d+)(?![\da-z(])/g)) {
      const rest = a.slice(0, term.index) + a.slice(term.index + term[0].length);
      const moved = `${b}${term[1]}${term[2]}`;
      yield swap ? `${moved}=${rest}` : `${rest}=${moved}`;
    }
  }
}

function diagnose(previous, line) {
  try {
    const written = parse(line);
    for (const slip of signSlips(previous)) {
      if (sameSolution(written.solution(), parse(slip).solution())) return "sign";
    }
    const squeezed = previous.replaceAll(" ", "");
    for (const m of squeezed.matchAll(/(-?\d+)\(([a-z])([+-])(\d+)\)/g)) {
      const wrong = squeezed.replaceAll(m[0], `${m[1]}${m[2]}${m[3]}${m[4]}`);
      if (same(line, parse(wrong))) return "bracket";
    }
    const before = parse(previous);
    if (/^[a-z]=-?\d+$/.test(line.replaceAll(" ", "")) && before.right.slope.isZero()) {
      return "arithmetic"; // the last step: a division done wrong
    }
    const parts = [before, written].map((e) => [e.left.slope, e.left.constant, e.right.slope, e.right.constant]);
    let different = 0;
    for (let i = 0; i < 4; i += 1) if (!parts[0][i].equals(parts[1][i])) different += 1;
    if (different === 1) return "arithmetic";
  } catch (error) {
    if (!(error instanceof Unsupported)) throw error;
  }
  return "other";
}

/** Throws Unsupported when the question itself cannot be checked. */
export function checkWorking(question, lines) {
  if (lines.length > 30) throw new Unsupported("send at most 30 lines");
  const target = parse(question).solution();
  const marks = [];
  let previous = question;
  for (const line of lines.map((x) => x.trim()).filter(Boolean)) {
    let solution;
    try {
      solution = parse(line).solution();
    } catch (problem) {
      if (!(problem instanceof Unsupported)) throw problem;
      marks.push(mark(line, null, `I could not check this line: ${problem.message}.`));
      continue;
    }
    const last = marks[marks.length - 1];
    if (sameSolution(solution, target)) {
      marks.push(mark(line, true, "Correct."));
    } else if (last && last.correct === false && sameSolution(solution, parse(previous).solution())) {
      marks.push(mark(line, false, "Follows from the mistake above.", "carried"));
    } else {
      const kind = diagnose(previous, line);
      marks.push(mark(line, false, NOTES[kind], kind));
    }
    previous = line;
  }
  return marks;
}
