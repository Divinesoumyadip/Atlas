// Answer by quoting the book, the safety rules, and the small tool-choosing agent.
// Port of src/atlas/tutor/answer.py, safety.py and agent.py.
// No language model writes anything, so nothing can be invented.

import { parse, Unsupported } from "./expr.mjs";
import { contentWords } from "./retrieve.mjs";
import { checkWorking } from "./steps.mjs";

/** A message the person can fix and send again. The server answers 422. */
export class BadInput extends Error {}

const THRESHOLD = 0.25; // chosen on eval/dev_questions.tsv by scripts/measure_p6.py
const REFUSAL = "I can't find that in the book. Try other words, or ask your teacher.";

const DISTRESS = new RegExp(
  String.raw`\b(kill(ing)? myself|suicid\w*|want to die|end(ing)? my life|hurt(ing)? myself|self[- ]?harm` +
    String.raw`|cut(ting)? myself|no reason to live|(someone|he|she) (hits|touches|hurts) me` +
    String.raw`|being (abused|bullied)|(don'?t|do not) want to wake up|better off without me` +
    String.raw`|can'?t (do this|go on) any ?more|nothing matters)\b`,
  "i",
);
export const SUPPORT =
  "This sounds important, and you deserve help from a person, not a study app. Please tell a " +
  "trusted adult today. In India you can call Tele-MANAS on 14416 for mental health support, " +
  "or the child helpline on 1098. If you are in danger now, call 112.";
export const needsSupport = (text) => DISTRESS.test(text);

export function answer(index, question) {
  if (!question.trim() || question.length > 500) throw new BadInput("a question must be 1 to 500 characters");
  const best = index.search(question, 1)[0];
  if (index.coverage(question, best) < THRESHOLD) return { found: false, text: REFUSAL, citations: [] };
  const chunk = index.chunks[best];
  const words = new Set(contentWords(question));
  const sentences = chunk.text
    .replaceAll("\n\n", " ")
    .split(/(?<=[.?!])\s+/)
    .filter(Boolean);
  const score = sentences.map((s) => {
    let sum = 0;
    for (const w of new Set(contentWords(s))) if (words.has(w)) sum += index.idf.get(w) ?? 0;
    return sum;
  });
  let start = 0;
  score.forEach((s, i) => {
    if (s > score[start]) start = i;
  });
  const picked = sentences.slice(start, start + 2);
  const citations = picked.map((sentence) => ({
    sentence,
    chunk_id: chunk.id,
    section: chunk.section,
    section_title: chunk.section_title,
    page: chunk.page_start,
    passage: chunk.text,
  }));
  return { found: true, text: picked.join(" "), citations };
}

const MAX_STEPS = 4;
const LOOKUP = {
  sign: "moving a term across the equals sign, sign error",
  bracket: "expand brackets, multiply every term",
  arithmetic: "check your answer in the original equation",
};

function cite(turn, index, query) {
  turn.trace.push(`search_textbook: ${query}`);
  const found = answer(index, query);
  turn.citations = found.citations;
  return found.text;
}

/** One question, or a question on the first line and working on the lines below. */
export function respond(index, message) {
  if (message.length > 2000) throw new BadInput("that message is too long; send at most 2000 characters");
  if (needsSupport(message)) return { reply: SUPPORT, trace: ["safety: support message"], marks: [], citations: [] };
  const lines = message
    .trim()
    .split(/\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]/)
    .map((x) => x.trim())
    .filter(Boolean);
  if (!lines.length) throw new BadInput("type a question or your working first");
  const turn = { reply: "", trace: [], marks: [], citations: [] };
  let isEquation;
  try {
    parse(lines[0]);
    isEquation = true;
  } catch (why) {
    if (!(why instanceof Unsupported)) throw why;
    isEquation = false;
    // Working we cannot read must not be answered with an unrelated quote from the book.
    const looksLikeMaths = lines[0].includes("=") && (lines.length > 1 || !/[a-z]{2}/.test(lines[0]));
    if (looksLikeMaths) {
      return {
        reply: `I can only check linear equations: ${why.message}.`,
        trace: ["check_working: unreadable"],
        marks: [],
        citations: [],
      };
    }
  }
  if (!isEquation) {
    turn.reply = cite(turn, index, lines.join(" ").slice(0, 500));
  } else if (lines.length === 1) {
    // Give a way in, not the answer.
    turn.trace.push("hint: first step");
    turn.reply =
      "Try the first step yourself, then send your lines. " +
      cite(turn, index, "which operation to undo first when solving an equation");
  } else {
    turn.trace.push("check_working");
    let marks;
    try {
      marks = checkWorking(lines[0], lines.slice(1));
    } catch (error) {
      if (error instanceof Unsupported) throw new BadInput(error.message);
      throw error;
    }
    turn.marks = marks;
    const wrong = marks.find((m) => m.correct === false);
    if (wrong) {
      turn.reply = `Look at '${wrong.line}'. ${wrong.note}`;
      if (wrong.mistake in LOOKUP) turn.reply += ` From your book: ${cite(turn, index, LOOKUP[wrong.mistake])}`;
    } else if (marks.some((m) => m.correct === null)) {
      turn.reply = "I could not check every line. See the notes beside them.";
    } else {
      const lastLine = marks[marks.length - 1].line;
      const done = parse(lastLine);
      const solved = done.letter && lastLine.replaceAll(" ", "").startsWith(`${done.letter}=`);
      turn.reply = `Every line is right.${solved ? "" : " Keep going."}`;
    }
  }
  if (turn.trace.length > MAX_STEPS) throw new Error("the agent took too many steps");
  return turn;
}
