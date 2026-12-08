import test from "node:test";
import assert from "node:assert/strict";

import {
  distanceName,
  embeddingPreview,
  formatCount,
  formatNumber,
  metadataText,
  shortId,
} from "../format.js";

test("an unavailable count is not zero", () => {
  assert.equal(formatCount(null), "unavailable");
  assert.equal(formatCount(undefined), "unavailable");
  assert.equal(formatCount(0), "0");
  assert.equal(formatNumber(1200), new Intl.NumberFormat().format(1200));
});

test("ids are shortened only when they are longer than the window", () => {
  assert.equal(shortId("short"), "short");
  assert.equal(shortId("1234567890abcdef", 4, 4), "1234…cdef");
});

test("metadata is rendered as text, never markup", () => {
  assert.equal(metadataText({ a: 1 }), '{"a":1}');
  assert.equal(metadataText(null), "—");
});

test("embeddings show a bounded preview and their dimension", () => {
  assert.equal(embeddingPreview([1, 2, 3, 4, 5]), "[1, 2, 3, 4 … (5d)]");
  assert.equal(embeddingPreview(null), "—");
});

test("distance reads the Chroma configuration shape", () => {
  assert.equal(distanceName({ hnsw: { space: "cosine" } }), "cosine");
  assert.equal(distanceName("l2"), "l2");
});
