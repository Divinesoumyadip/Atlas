// The routes, written against plain Request and Response so tests and Netlify run the same code.
// Port of src/atlas/api/app.py. Not ported: /api/photo (needs PyTorch), /api/speak (needs
// espeak-ng; the page uses the browser's voice), /api/ask/stream and /metrics.

import { timingSafeEqual } from "node:crypto";
import data from "./data.mjs";
import { Index } from "./retrieve.mjs";
import { respond, BadInput } from "./tutor.mjs";
import { Memory, SKILLS } from "./memory.mjs";
import { question as newQuestion } from "./synthetic.mjs";
import { parse } from "./expr.mjs";

const json = (body, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
const fail = (status, detail) => json({ detail }, status);

const same = (a, b) => {
  const x = Buffer.from(a);
  const y = Buffer.from(b);
  return x.length === y.length && timingSafeEqual(x, y);
};

let index;
const search = () => (index ??= new Index());

/** Plain data, not a class, so a body that is not valid reports a message the page can show. */
function checkWork(body) {
  const bad = (m) => {
    throw new BadInput(m);
  };
  if (typeof body !== "object" || body === null) bad("send a JSON body");
  const { student, skill, question, lines } = body;
  if (typeof student !== "string" || !/^[a-z0-9]{4,16}$/.test(student)) bad("a student code is 4 to 16 lowercase letters or digits");
  if (typeof skill !== "string") bad("skill is required");
  if (typeof question !== "string" || question.length > 100) bad("question must be at most 100 characters");
  if (!Array.isArray(lines) || lines.length < 1 || lines.length > 30) bad("send 1 to 30 lines of working");
  if (lines.some((l) => typeof l !== "string" || l.length > 100)) bad("each line must be at most 100 characters");
  return { student, skill, question, lines };
}

export function createHandler({ store, teacherToken, rng = Math.random }) {
  const memory = new Memory(store);

  const teacher = (req) => {
    const given = req.headers.get("x-teacher-token") ?? "";
    return Boolean(teacherToken) && same(given, teacherToken);
  };

  return async function handle(req) {
    const { pathname } = new URL(req.url);
    const path = pathname.replace(/\/+$/, "") || "/";
    try {
      if (path === "/health" && req.method === "GET") {
        return json({ ok: true, passages: data.chunks.length, photo: false, speech: "browser" });
      }
      if (path === "/api/ask" && req.method === "POST") {
        const body = await req.json().catch(() => null);
        const message = body?.message;
        if (typeof message !== "string" || message.length < 1 || message.length > 2000) {
          return fail(422, "a message must be 1 to 2000 characters");
        }
        return json(respond(search(), message));
      }
      if (path === "/api/check" && req.method === "POST") {
        const body = checkWork(await req.json().catch(() => null));
        if (!SKILLS.includes(body.skill)) return fail(422, "Unknown skill.");
        const turn = respond(search(), [body.question, ...body.lines].join("\n"));
        if (turn.marks.length && turn.marks.every((m) => m.correct !== null)) {
          const wrong = turn.marks.find((m) => !m.correct);
          const last = turn.marks[turn.marks.length - 1].line.replaceAll(" ", "");
          const finished = !wrong && /^[A-Za-z]+$/.test(last.split("=")[0]);
          if (wrong || finished) await memory.record(body.student, body.skill, !wrong, wrong ? wrong.mistake : null);
        }
        return json(turn);
      }
      const next = path.match(/^\/api\/next\/([^/]+)$/);
      if (next && req.method === "GET") {
        const student = decodeURIComponent(next[1]);
        const skill = await memory.nextSkill(student);
        const question = newQuestion(skill, rng);
        parse(question);
        return json({ skill, question, mastery: await memory.mastery(student) });
      }
      if (path === "/api/teacher" && req.method === "GET") {
        if (!teacher(req)) return fail(401, "Enter the teacher token your school gave you.");
        return json(await memory.overview());
      }
      const forget = path.match(/^\/api\/students\/([^/]+)$/);
      if (forget && req.method === "DELETE") {
        if (!teacher(req)) return fail(401, "Enter the teacher token your school gave you.");
        return json({ deleted: await memory.forget(decodeURIComponent(forget[1])) });
      }
      if (path === "/api/photo" && req.method === "POST") {
        return fail(503, "Photo reading is not set up. Type your working instead.");
      }
      if (path === "/api/speak" && req.method === "POST") {
        return fail(503, "Reading aloud is not available here.");
      }
      return fail(404, "Not found.");
    } catch (error) {
      if (error instanceof BadInput) return fail(422, error.message);
      console.error(error);
      return fail(500, "Something went wrong on our side. Try again.");
    }
  };
}
