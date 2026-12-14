// Hybrid search in memory: BM25 and LSA, merged by reciprocal rank.
// Port of src/atlas/tutor/retrieve.py and src/atlas/data/embed.py. The LSA basis and the
// passage vectors were computed in Python and are read from data.mjs.

import data from "./data.mjs";

const STOP = new Set(
  `a an the is are am was be do does did i my me we you it of to in on for and or with what
    how why when which who can could should would that this these those if so as at by from not
    no get got tell one`.split(/\s+/),
);

export const tokens = (text) => text.toLowerCase().match(/[a-z]+|\d+/g) ?? [];

/** Words that carry meaning, with a crude plural strip. */
export const contentWords = (text) =>
  tokens(text)
    .filter((t) => !STOP.has(t))
    .map((t) => (t.length > 3 && t.endsWith("s") ? t.slice(0, -1) : t));

const counter = (words) => {
  const out = new Map();
  for (const w of words) out.set(w, (out.get(w) ?? 0) + 1);
  return out;
};

const unit = (vector) => {
  let sum = 0;
  for (const x of vector) sum += x * x;
  const norm = Math.sqrt(sum);
  return norm > 1e-12 ? vector.map((x) => x / norm) : null;
};

function embed(text) {
  const { vocabulary, idf, basis } = data.lsa;
  const weights = new Array(idf.length).fill(0);
  for (const [term, count] of counter(tokens(text))) {
    const at = vocabulary[term];
    if (at !== undefined) weights[at] = (1 + Math.log(count)) * idf[at];
  }
  let sum = 0;
  for (const x of weights) sum += x * x;
  const norm = Math.sqrt(sum);
  const w = norm ? weights.map((x) => x / norm) : weights;
  const dims = basis[0]?.length ?? 0;
  const vector = new Array(dims).fill(0);
  for (let t = 0; t < w.length; t += 1) {
    if (w[t] === 0) continue;
    for (let d = 0; d < dims; d += 1) vector[d] += basis[t][d] * w[t];
  }
  let total = 0;
  for (const x of vector) total += x * x;
  return Math.sqrt(total) > 1e-12 ? unit(vector) : null;
}

export class Index {
  constructor(chunks = data.chunks) {
    if (chunks.length < 2) throw new RangeError("need at least two passages");
    this.chunks = chunks;
    const texts = chunks.map((c) => `${c.section_title} ${c.text}`);
    this.counts = texts.map((t) => counter(contentWords(t)));
    this.lengths = this.counts.map((c) => [...c.values()].reduce((a, b) => a + b, 0));
    this.meanLength = this.lengths.reduce((a, b) => a + b, 0) / chunks.length;
    const frequency = new Map();
    for (const c of this.counts) for (const w of c.keys()) frequency.set(w, (frequency.get(w) ?? 0) + 1);
    this.idf = new Map();
    for (const [w, n] of frequency) {
      this.idf.set(w, Math.log(1 + (chunks.length - n + 0.5) / (n + 0.5)));
    }
    this.unknownIdf = Math.log(1 + 2 * chunks.length);
    this.vectors = data.vectors;
  }

  bm25(query) {
    const words = new Set(contentWords(query));
    return this.counts.map((counts, i) => {
      const norm = 1.2 * (0.25 + (0.75 * this.lengths[i]) / this.meanLength);
      let score = 0;
      for (const w of words) {
        const c = counts.get(w);
        if (c) score += (this.idf.get(w) * c * 2.2) / (c + norm);
      }
      return score;
    });
  }

  dense(query) {
    const q = embed(query);
    return this.vectors.map((v) => {
      if (!q || !v) return 0;
      let dot = 0;
      for (let i = 0; i < q.length; i += 1) dot += q[i] * v[i];
      return dot;
    });
  }

  /** Indexes of the best passages. method: bm25, lsa, hybrid or rerank. */
  search(query, k = 3, method = "hybrid") {
    if (!["bm25", "lsa", "hybrid", "rerank"].includes(method)) throw new RangeError(`unknown method ${method}`);
    const order = (scores) =>
      scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a] || a - b);
    const sparse = this.bm25(query);
    const dense = this.dense(query);
    if (method === "bm25") return order(sparse).slice(0, k);
    if (method === "lsa") return order(dense).slice(0, k);
    const fused = new Array(this.chunks.length).fill(0);
    for (const ranking of [order(sparse), order(dense)]) {
      ranking.forEach((i, rank) => {
        fused[i] += 1 / (60 + rank); // reciprocal rank fusion
      });
    }
    const top = order(fused).slice(0, Math.max(k, 8));
    if (method === "hybrid") return top.slice(0, k);
    const words = new Set(contentWords(query));
    const best = Math.max(...sparse) || 1;
    const rerank = (i) => {
      const title = new Set(contentWords(this.chunks[i].section_title));
      let overlap = 0;
      for (const w of words) if (title.has(w)) overlap += 1;
      return sparse[i] / best + 0.3 * Math.max(dense[i], 0) + 0.3 * overlap;
    };
    return top.sort((a, b) => rerank(b) - rerank(a) || a - b).slice(0, k);
  }

  /** Share of the question's meaning-bearing words (by rarity) found in passage i. */
  coverage(query, i) {
    const words = new Set(contentWords(query));
    let total = 0;
    let found = 0;
    for (const w of words) {
      total += this.idf.get(w) ?? this.unknownIdf;
      if (this.counts[i].get(w)) found += this.idf.get(w);
    }
    return total ? found / total : 0;
  }
}
