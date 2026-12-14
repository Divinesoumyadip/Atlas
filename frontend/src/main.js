import "@fontsource/literata/400.css";
import "@fontsource/literata/600.css";
import "@fontsource/hanken-grotesk/400.css";
import "@fontsource/hanken-grotesk/600.css";
import "@fontsource/hanken-grotesk/700.css";
import "./style.css";

const el = (id) => document.getElementById(id);
const SKILL_NAMES = { one_side: "One side", both_sides: "Both sides", brackets: "Brackets" };
let student = "";
let skill = "";
let question = "";
let speech = "server";
let lastInput = null;

async function call(path, init) {
  let response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new Error("Can't reach ATLAS. Check your connection and try again.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "Check what you typed and try again.");
  }
  return response.json();
}
const json = (body) => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const store = {
  get: (k) => { try { return localStorage.getItem(k) ?? ""; } catch { return ""; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch {} },
  del: (k) => { try { localStorage.removeItem(k); } catch {} },
};
const make = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
};

/** Errors from the practise buttons appear in the result card, where the person is looking. */
const notice = { set textContent(message) { if (message) show("bad", "Hold on", message); } };

/** Run an async handler, show its error in `out`, and keep the button from double-sending. */
function guard(out, run) {
  return async (event) => {
    event?.preventDefault?.();
    out.textContent = "";
    try { await run(); } catch (error) { out.textContent = error.message; }
  };
}

/* ---------- tabs ---------- */
const views = ["practise", "book", "teacher"];
function route() {
  const name = views.includes(location.hash.slice(1)) ? location.hash.slice(1) : "practise";
  for (const v of views) el(v).hidden = v !== name;
  document.querySelectorAll(".tabs a").forEach((a) => {
    if (a.dataset.tab === name) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);
route();

/* ---------- who am I ---------- */
const clean = (value) => value.toLowerCase().replace(/[^a-z0-9]/g, "");
for (const id of ["student", "erase"]) el(id).addEventListener("input", () => (el(id).value = clean(el(id).value)));

function setStudent(code) {
  student = code;
  el("welcome").hidden = Boolean(code);
  el("workspace").hidden = !code;
  el("who").hidden = !code;
  el("who").textContent = code ? `${code} · change` : "";
  if (code) store.set("atlas-student", code); else store.del("atlas-student");
}

el("start").addEventListener("submit", guard(el("start-note"), async () => {
  if (!el("student").reportValidity()) return;
  setStudent(el("student").value);
  await nextQuestion();
}));
el("who").addEventListener("click", () => {
  setStudent("");
  el("student").value = "";
  el("student").focus();
});

/* ---------- skills ---------- */
function showSkills(mastery, now) {
  el("skills").replaceChildren(
    ...Object.entries(mastery).map(([name, value]) => {
      const percent = Math.round(value * 100);
      const row = make("div", { className: name === now ? "skill now" : "skill", title: name === now ? "Practising this one" : "" });
      const bar = make("span", { className: "bar" }, make("i"));
      bar.firstChild.style.width = `${percent}%`;
      row.append(make("span", { textContent: SKILL_NAMES[name] ?? name }), bar, make("span", { textContent: `${percent}%` }));
      return row;
    }),
  );
}

/* ---------- working lines ---------- */
function addStep(value = "", focus = true) {
  const index = el("steps").children.length + 1;
  const input = make("input", { type: "text", value, autocomplete: "off", autocapitalize: "none", spellcheck: false, maxLength: 100, ariaLabel: `Line ${index}` });
  input.setAttribute("aria-label", `Line ${index}`);
  if (useOwnKeyboard) input.inputMode = "none";
  input.addEventListener("focus", () => (lastInput = input));
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") { event.preventDefault(); addStep(); }
    if (event.key === "Backspace" && input.value === "" && el("steps").children.length > 1) {
      event.preventDefault();
      const row = input.closest(".step");
      const before = row.previousElementSibling?.querySelector("input");
      row.remove();
      renumber();
      before?.focus();
    }
  });
  input.addEventListener("input", () => clearMarks());
  const item = make("li", { className: "step" }, make("span", { className: "no", textContent: String(index) }), make("div", { className: "field" }, input, make("span", { className: "mk" })));
  el("steps").append(item);
  if (focus) input.focus();
  return input;
}
function renumber() {
  [...el("steps").children].forEach((row, i) => {
    row.querySelector(".no").textContent = String(i + 1);
    row.querySelector("input").setAttribute("aria-label", `Line ${i + 1}`);
  });
}
function clearMarks() {
  for (const row of el("steps").children) {
    row.className = "step";
    row.querySelector(".mk").textContent = "";
    row.querySelector(".no").textContent = String([...el("steps").children].indexOf(row) + 1);
  }
}
function resetWork() {
  el("steps").replaceChildren();
  el("result").hidden = true;
  el("result").className = "card result";
  el("hint-source").replaceChildren();
}

const touch = matchMedia("(pointer: coarse)").matches;
let useOwnKeyboard = touch;
el("keys").addEventListener("pointerdown", (e) => e.preventDefault()); // keep focus in the line
el("keys").addEventListener("click", (event) => {
  const key = event.target.closest("button")?.dataset.k;
  if (!key) return;
  const input = lastInput && lastInput.isConnected ? lastInput : el("steps").querySelector("input:last-of-type") ?? addStep(false);
  input.focus();
  if (key === "↵") return void addStep();
  const [from, to] = [input.selectionStart ?? input.value.length, input.selectionEnd ?? input.value.length];
  if (key === "⌫") {
    const start = from === to ? Math.max(0, from - 1) : from;
    input.setRangeText("", start, to, "end");
  } else {
    input.setRangeText(key, from, to, "end");
  }
  input.dispatchEvent(new Event("input"));
});
el("abc").addEventListener("click", () => {
  useOwnKeyboard = !useOwnKeyboard;
  el("steps").querySelectorAll("input").forEach((i) => (i.inputMode = useOwnKeyboard ? "none" : "text"));
  el("abc").textContent = useOwnKeyboard ? "Use my phone’s keyboard instead" : "Use the maths keys instead";
  lastInput?.focus();
});
if (!touch) el("abc").hidden = true;
el("add").addEventListener("click", () => addStep());

/* ---------- questions and checking ---------- */
async function nextQuestion() {
  const next = await call(`/api/next/${student}`);
  ({ skill, question } = next);
  const shown = el("question");
  shown.replaceChildren(make("span", { textContent: question }));
  el("skill-badge").textContent = SKILL_NAMES[skill] ?? skill;
  showSkills(next.mastery, skill);
  resetWork();
  addStep(); // focus the first line
  if (touch) window.scrollTo({ top: 0, behavior: "smooth" });
}
el("next").addEventListener("click", guard(notice, nextQuestion));
el("again").addEventListener("click", guard(notice, async () => { await nextQuestion(); el("again").hidden = true; }));

function show(kind, verdict, note) {
  const box = el("result");
  box.hidden = false;
  box.className = `card result ${kind}`;
  el("verdict").textContent = verdict;
  el("note").textContent = note;
  box.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function showSource(box, source) {
  box.replaceChildren();
  if (!source) return;
  const cite = make("details", {}, make("summary", { textContent: `From section ${source.section}, ${source.section_title}, page ${source.page}` }), make("blockquote", { textContent: source.passage }));
  box.append(cite);
}

el("check").addEventListener("click", guard(notice, async () => {
  const rows = [...el("steps").children].filter((r) => r.querySelector("input").value.trim());
  if (!rows.length) throw new Error("Write your first step, then check it.");
  el("check").disabled = true;
  try {
    const turn = await call("/api/check", json({ student, skill, question, lines: rows.map((r) => r.querySelector("input").value.trim()) }));
    clearMarks();
    turn.marks.forEach((m, i) => {
      const row = rows[i];
      if (!row) return;
      row.classList.add(m.correct === null ? "unsure" : m.correct ? "right" : "wrong");
      row.querySelector(".no").textContent = m.correct === null ? "?" : m.correct ? "✓" : "✗";
      row.querySelector(".mk").textContent = m.correct === null ? m.note : m.correct ? "" : m.note;
    });
    const wrong = turn.marks.some((m) => m.correct === false);
    const unsure = turn.marks.some((m) => m.correct === null);
    const done = !wrong && !unsure && /^Every line is right\.$/.test(turn.reply);
    el("hint-source").replaceChildren();
    show(wrong ? "bad" : done ? "good" : "", wrong ? "There’s a mistake" : done ? "Solved. Every line is right." : unsure ? "Some lines I couldn’t check" : "Right so far", turn.reply);
    showSource(el("hint-source"), turn.citations[0]);
    el("again").hidden = !done;
    if (done) el("again").focus();
    // The model refreshes after each recorded attempt.
    if (done || wrong) call(`/api/next/${student}`).then((n) => showSkills(n.mastery, skill)).catch(() => {});
  } finally {
    el("check").disabled = false;
  }
}));

el("hint").addEventListener("click", guard(notice, async () => {
  const turn = await call("/api/ask", json({ message: question }));
  show("", "A way in", turn.reply);
  el("again").hidden = true;
  showSource(el("hint-source"), turn.citations[0]);
}));

/* ---------- ask the book ---------- */
el("ask").addEventListener("submit", guard(el("listen-note"), async () => {
  const turn = await call("/api/ask", json({ message: el("q").value }));
  el("answer").hidden = false;
  el("reply").textContent = turn.reply;
  el("listen").hidden = !turn.citations.length;
  showSource(el("source"), turn.citations[0]);
}));
document.querySelectorAll(".chip").forEach((chip) =>
  chip.addEventListener("click", () => { el("q").value = chip.textContent; el("ask").requestSubmit(); }),
);
el("listen").addEventListener("click", guard(el("listen-note"), async () => {
  const text = el("reply").textContent.slice(0, 500);
  if (speech === "browser") {
    if (!("speechSynthesis" in window)) throw new Error("Reading aloud is not available on this device.");
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
    return;
  }
  const response = await fetch("/api/speak", json({ text }));
  if (!response.ok) throw new Error("Reading aloud is not available right now.");
  await new Audio(URL.createObjectURL(await response.blob())).play();
}));

/* ---------- teacher ---------- */
el("token-form").addEventListener("submit", guard(el("teacher-note"), async () => {
  const rows = await call("/api/teacher", { headers: { "X-Teacher-Token": el("token").value } });
  el("class").hidden = !rows.length;
  if (!rows.length) el("teacher-note").textContent = "No one has practised yet.";
  el("class").replaceChildren(
    ...rows.map((r) => {
      const percent = Math.round(r.mastery * 100);
      return make("article", { className: "student" },
        make("header", {}, make("h3", { textContent: r.student }), make("span", { className: percent < 50 ? "score low" : "score", textContent: `${percent}% on ${r.weakest_skill.replace(/_/g, " ")}` })),
        make("p", { className: "why", textContent: `${r.why} · ${r.attempts} attempt${r.attempts === 1 ? "" : "s"} in total` }),
        make("p", { textContent: r.next_step }));
    }),
  );
}));
el("erase-form").addEventListener("submit", guard(el("erase-note"), async () => {
  const code = el("erase").value;
  if (!confirm(`Delete every attempt saved for ${code}? This cannot be undone.`)) return;
  const out = await call(`/api/students/${code}`, { method: "DELETE", headers: { "X-Teacher-Token": el("token").value } });
  el("erase-note").textContent = `Deleted ${out.deleted} attempt${out.deleted === 1 ? "" : "s"}.`;
}));

/* ---------- start ---------- */
fetch("/health").then((r) => r.json()).then((h) => { speech = h.speech ?? "server"; }).catch(() => {});
const saved = store.get("atlas-student");
if (/^[a-z0-9]{4,16}$/.test(saved)) {
  setStudent(saved);
  nextQuestion().catch((e) => { el("note").textContent = e.message; });
}
