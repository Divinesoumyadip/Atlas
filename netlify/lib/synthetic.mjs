// A new practice question for a skill. Port of the question half of src/atlas/checker/synthetic.py.

import { BadInput } from "./tutor.mjs";

const lin = (a, b) => (a === 1 ? "x" : `${a}x`) + (b ? (b > 0 ? `+${b}` : `${b}`) : "");
const int = (rng, lo, hi) => lo + Math.floor(rng() * (hi - lo + 1));
const pick = (rng, list) => list[Math.floor(rng() * list.length)];

export function question(skill, rng = Math.random) {
  const a = int(rng, 3, 9);
  const x = pick(rng, [-9, -8, -7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
  const b = pick(rng, Array.from({ length: 25 }, (_, i) => i - 12).filter((n) => Math.abs(n) > 1));
  if (skill === "one_side") return `${lin(a, b)}=${a * x + b}`;
  if (skill === "both_sides") {
    const c = int(rng, 1, a - 2);
    const total = (a - c) * x + b;
    return `${lin(a, b)}=${lin(c, total)}`;
  }
  if (skill === "brackets") return `${a}(x${b > 0 ? `+${b}` : b})=${a * (x + b)}`;
  throw new BadInput(`unknown skill ${skill}`);
}
