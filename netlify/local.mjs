// Run the same handler and the built page on this computer: node netlify/local.mjs
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join, normalize } from "node:path";
import { createHandler } from "./lib/api.mjs";
import { MemoryStore } from "./lib/memory.mjs";

const handle = createHandler({ store: new MemoryStore(), teacherToken: process.env.ATLAS_TEACHER_TOKEN });
const root = new URL("../frontend/dist/", import.meta.url).pathname;
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".woff2": "font/woff2", ".woff": "font/woff" };

createServer(async (req, res) => {
  if (req.url.startsWith("/api/") || req.url === "/health") {
    const body = ["GET", "HEAD"].includes(req.method) ? undefined : await new Promise((ok) => {
      const parts = [];
      req.on("data", (c) => parts.push(c)).on("end", () => ok(Buffer.concat(parts)));
    });
    const out = await handle(new Request(`http://localhost${req.url}`, { method: req.method, headers: req.headers, body }));
    res.writeHead(out.status, Object.fromEntries(out.headers));
    return res.end(Buffer.from(await out.arrayBuffer()));
  }
  const file = join(root, normalize(req.url.split("?")[0]).replace(/^\/$/, "/index.html"));
  try {
    res.writeHead(200, { "content-type": types[extname(file)] ?? "application/octet-stream" });
    res.end(await readFile(file));
  } catch {
    res.writeHead(404).end("Not found");
  }
}).listen(8888, () => console.log("http://localhost:8888"));
