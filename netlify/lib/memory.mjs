// What each student has tried, how well each skill looks, and what to practise next.
// Port of src/atlas/tutor/memory.py and the feature rows of src/atlas/mastery/features.py.
// Students are random codes, never names. Attempts live in Netlify Blobs, one blob per
// attempt, because Blobs has no safe read-modify-write.

import data from "./data.mjs";
import { BadInput } from "./tutor.mjs";

export const SKILLS = ["one_side", "both_sides", "brackets"];
const SIMULATOR_SKILLS = 6; // the mastery model was trained on six skills
const CODE = /^[a-z0-9]{4,16}$/;
export const ADVICE = {
  sign: "Practise moving terms across: do the same to both sides, aloud.",
  bracket: "Do three expansions, drawing an arrow to every term in the bracket.",
  arithmetic: "Ask them to substitute each answer back into the question.",
  other: "Work one example together and ask them to explain each line.",
};

export const checkCode = (student) => {
  if (!CODE.test(student)) throw new BadInput("a student code is 4 to 16 lowercase letters or digits");
  return student;
};

/** The model's inputs for the next medium question on `skill`, given the attempts so far. */
function features(history, skill) {
  const id = data.skill_id[skill];
  const past = history.map((h, position) => ({ id: data.skill_id[h.skill], correct: h.correct ? 1 : 0, position }));
  const mine = past.filter((p) => p.id === id);
  const right = mine.reduce((a, p) => a + p.correct, 0);
  const recent = mine.slice(-3).map((p) => p.correct);
  const totalRight = past.reduce((a, p) => a + p.correct, 0);
  const last = mine[mine.length - 1];
  return [
    ...Array.from({ length: SIMULATOR_SKILLS }, (_, i) => (i === id ? 1 : 0)),
    2,
    mine.length,
    right,
    mine.length - right,
    (right + 1) / (mine.length + 2),
    past.length,
    (totalRight + 1) / (past.length + 2),
    last ? last.correct : 0.5,
    recent.length ? recent.reduce((a, b) => a + b, 0) / recent.length : 0.5,
    last ? past.length - last.position : -1,
  ];
}

export function mastery(history) {
  const { mean, scale, coef, intercept } = data.mastery;
  const out = {};
  for (const skill of SKILLS) {
    const row = features(history, skill);
    let z = intercept;
    row.forEach((x, i) => {
      z += ((x - mean[i]) / scale[i]) * coef[i];
    });
    out[skill] = 1 / (1 + Math.exp(-z));
  }
  return out;
}

const round2 = (x) => Math.round(x * 100 + Number.EPSILON * 0) / 100;

/** The weakest skill; among equals, the least practised. */
export function nextSkill(history) {
  const m = mastery(history);
  const tries = (s) => history.filter((h) => h.skill === s).length;
  return [...SKILLS].sort((a, b) => round2(m[a]) - round2(m[b]) || tries(a) - tries(b))[0];
}

export function overviewOf(byStudent) {
  const rows = [];
  for (const [student, history] of byStudent) {
    const m = mastery(history);
    const weakest = SKILLS.reduce((a, b) => (m[b] < m[a] ? b : a));
    const counts = new Map();
    let wrong = 0;
    let tries = 0;
    for (const h of history) {
      if (h.skill !== weakest) continue;
      tries += 1;
      if (!h.correct) {
        wrong += 1;
        if (h.mistake) counts.set(h.mistake, (counts.get(h.mistake) ?? 0) + 1);
      }
    }
    const main = [...counts.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] ?? null;
    rows.push({
      student,
      attempts: history.length,
      weakest_skill: weakest,
      mastery: round2(m[weakest]),
      why: `${wrong} of ${tries} wrong${main ? `, mostly ${main} mistakes` : ""}`,
      next_step: main ? ADVICE[main] : "Set a few mixed questions.",
    });
  }
  return rows.sort((a, b) => a.mastery - b.mastery);
}

/** In-process store for tests and local runs. */
export class MemoryStore {
  constructor() {
    this.attempts = new Map();
  }
  async add(student, attempt) {
    if (!this.attempts.has(student)) this.attempts.set(student, []);
    this.attempts.get(student).push(attempt);
  }
  async history(student) {
    return [...(this.attempts.get(student) ?? [])];
  }
  async everyone() {
    return new Map([...this.attempts].map(([s, h]) => [s, [...h]]));
  }
  async forget(student) {
    const n = (this.attempts.get(student) ?? []).length;
    this.attempts.delete(student);
    return n;
  }
}

/** Netlify Blobs store: attempts/{student}/{time}-{random}, one blob each. */
export class BlobStore {
  constructor(store) {
    this.store = store;
  }
  async add(student, attempt) {
    const key = `attempts/${student}/${String(Date.now()).padStart(15, "0")}-${crypto.randomUUID()}`;
    await this.store.setJSON(key, attempt);
  }
  async history(student) {
    const { blobs } = await this.store.list({ prefix: `attempts/${student}/` });
    const keys = blobs.map((b) => b.key).sort();
    const rows = await Promise.all(keys.map((k) => this.store.get(k, { type: "json" })));
    return rows.filter(Boolean);
  }
  async everyone() {
    const { directories } = await this.store.list({ prefix: "attempts/", directories: true });
    const out = new Map();
    for (const dir of directories) {
      const student = dir.replace(/^attempts\//, "").replace(/\/$/, "");
      out.set(student, await this.history(student));
    }
    return out;
  }
  async forget(student) {
    const { blobs } = await this.store.list({ prefix: `attempts/${student}/` });
    await Promise.all(blobs.map((b) => this.store.delete(b.key)));
    return blobs.length;
  }
}

export class Memory {
  constructor(store) {
    this.store = store;
  }
  async record(student, skill, correct, mistake = null) {
    if (!SKILLS.includes(skill)) throw new BadInput(`unknown skill ${skill}`);
    await this.store.add(checkCode(student), { skill, correct: Boolean(correct), mistake });
  }
  async mastery(student) {
    return mastery(await this.store.history(checkCode(student)));
  }
  async nextSkill(student) {
    return nextSkill(await this.store.history(checkCode(student)));
  }
  async overview() {
    return overviewOf(await this.store.everyone());
  }
  async forget(student) {
    return this.store.forget(checkCode(student));
  }
}
