// The JavaScript server must give the same answers as the Python one on the same inputs.
// parity.json is written by scripts/export_netlify.py from the Python code.

import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Index } from "../lib/retrieve.mjs";
import { respond, BadInput, needsSupport } from "../lib/tutor.mjs";
import { Unsupported } from "../lib/expr.mjs";
import { mastery, nextSkill, SKILLS } from "../lib/memory.mjs";

const parity = JSON.parse(readFileSync(new URL("./parity.json", import.meta.url)));
const index = new Index();

test("search ranks the same passages", () => {
  const bad = parity.searches.filter(
    (s) => JSON.stringify(index.search(s.question, 3)) !== JSON.stringify(s.top3),
  );
  assert.equal(bad.length, 0, JSON.stringify(bad.slice(0, 3).map((b) => b.question)));
});

test("turns match: reply, trace, marks, citations", () => {
  let checked = 0;
  const misses = [];
  for (const c of parity.turns) {
    let got;
    try {
      got = respond(index, c.message);
    } catch (e) {
      if (!(e instanceof BadInput || e instanceof Unsupported)) throw e;
      if (c.error === undefined) misses.push({ message: c.message.slice(0, 60), got: `error: ${e.message}` });
      continue;
    }
    checked += 1;
    if (c.error !== undefined) {
      misses.push({ message: c.message.slice(0, 60), want: `error ${c.error}` });
      continue;
    }
    if (JSON.stringify(got) !== JSON.stringify({ reply: c.reply, trace: c.trace, marks: c.marks, citations: c.citations })) {
      misses.push({ message: c.message.slice(0, 60), want: c.reply.slice(0, 80), got: got.reply.slice(0, 80) });
    }
  }
  assert.ok(checked > 800, `only ${checked} turns ran`);
  assert.equal(misses.length, 0, JSON.stringify(misses.slice(0, 5), null, 1));
});

test("mastery predictions match to 6 decimals", () => {
  for (const c of parity.mastery) {
    const history = c.history.map(([skill, correct]) => ({ skill, correct: Boolean(correct), mistake: null }));
    const got = mastery(history);
    for (const s of SKILLS) assert.ok(Math.abs(got[s] - c.mastery[s]) < 1e-6, `${s} ${got[s]} vs ${c.mastery[s]}`);
    assert.equal(nextSkill(history), c.next_skill);
  }
});

test("distress messages get the support reply", () => {
  for (const c of parity.distress) assert.equal(needsSupport(c.text), c.needs_support, c.text);
});
