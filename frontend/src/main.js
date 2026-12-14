import "@fontsource/literata/400.css";
import "@fontsource/hanken-grotesk/400.css";
import "@fontsource/hanken-grotesk/600.css";
import "./style.css";


const el = (id) => document.getElementById(id);
const input = (id) => el(id);
let skill = "";
let question = "";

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

const json = (body) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

/** Run a handler and show any error where the person is looking. */
function on(id, event, out, run) {
  el(id).addEventListener(event, (e) => {
    if (event !== "change") e.preventDefault();
    el(out).textContent = "";
    run().catch((error) => (el(out).textContent = error.message));
  });
}

on("next", "click", "note", async () => {
  const code = input("student");
  if (!code.reportValidity()) return;
  const next = await call(`/api/next/${code.value}`);
  ({ skill, question } = next);
  el("question").textContent = `Solve ${question}`;
  el("lines").value = "";
  el("marks").replaceChildren();
});

on("work", "submit", "note", async () => {
  if (!question) throw new Error("Choose “Give me a question” first.");
  const lines = el("lines").value.split("\n").filter((l) => l.trim());
  const turn = await call("/api/check", json({ student: input("student").value, skill, question, lines }));
  el("marks").replaceChildren(
    ...turn.marks.map((m) => {
      const item = document.createElement("li");
      item.className = m.correct === null ? "unsure" : m.correct ? "right" : "wrong";
      const sign = m.correct === null ? "?" : m.correct ? "✓" : "✗";
      const word = m.correct === null ? "Not checked" : m.correct ? "Right" : "Wrong";
      item.innerHTML = `<span class="sign" aria-hidden="true">${sign}</span><span class="hidden">${word}: </span><span class="line"></span><small></small>`;
      item.querySelector(".line").textContent = m.line;
      item.querySelector("small").textContent = m.correct ? "" : m.note;
      return item;
    }),
  );
  el("note").textContent = turn.reply;
});

on("photo", "change", "note", async () => {
  const file = input("photo").files?.[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  const { lines } = await call("/api/photo", { method: "POST", body: form });
  el("lines").value = lines.join("\n");
  el("note").textContent = "Check that I read your lines correctly, then choose “Check my working”.";
});

on("ask", "submit", "reply", async () => {
  const turn = await call("/api/ask", json({ message: input("q").value }));
  el("reply").textContent = turn.reply;
  el("listen").hidden = !turn.citations.length;
  const source = turn.citations[0];
  el("source").replaceChildren();
  if (!source) return;
  const cite = document.createElement("details");
  cite.innerHTML = "<summary></summary><blockquote></blockquote>";
  cite.querySelector("summary").textContent = `From section ${source.section}, ${source.section_title}, page ${source.page}`;
  cite.querySelector("blockquote").textContent = source.passage;
  el("source").append(cite);
});

on("listen", "click", "listen-note", async () => {
  const response = await fetch("/api/speak", json({ text: el("reply").textContent.slice(0, 500) }));
  if (!response.ok) throw new Error("Reading aloud is not available right now.");
  await new Audio(URL.createObjectURL(await response.blob())).play();
});

on("token-form", "submit", "teacher-note", async () => {
  const rows = await call("/api/teacher", { headers: { "X-Teacher-Token": input("token").value } });
  el("class").hidden = !rows.length;
  if (!rows.length) el("teacher-note").textContent = "No one has practised yet.";
  el("class").querySelector("tbody").replaceChildren(
    ...rows.map((r) => {
      const tr = document.createElement("tr");
      for (const [label, value] of [["Student", r.student], ["Weakest skill", r.weakest_skill.replace(/_/g, " ")], ["Why", r.why], ["Next step", r.next_step]]) {
        const td = document.createElement("td");
        td.dataset.label = label;
        td.textContent = value;
        tr.append(td);
      }
      return tr;
    }),
  );
});
