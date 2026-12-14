import { getStore } from "@netlify/blobs";
import { createHandler } from "../lib/api.mjs";
import { BlobStore } from "../lib/memory.mjs";

const handle = createHandler({
  store: new BlobStore(getStore({ name: "attempts", consistency: "strong" })),
  teacherToken: Netlify.env.get("ATLAS_TEACHER_TOKEN"),
});

export default async (req) => handle(req);

export const config = {
  path: ["/api/*", "/health"],
  rateLimit: { windowLimit: 120, windowSize: 60, aggregateBy: ["ip", "domain"] },
};
