import test from "node:test";
import assert from "node:assert/strict";

import {
  normalizeImport,
  parseEmbedding,
  parseEmbeddings,
  parseIdList,
  parseMetadata,
  parsePositiveInt,
  ValidationError,
} from "../validate.js";

test("an embedding must match the collection dimension", () => {
  assert.deepEqual(parseEmbedding("[1,2,3]", 3), [1, 2, 3]);
  assert.throws(() => parseEmbedding("[1,2]", 3), ValidationError);
  assert.throws(() => parseEmbedding("[1,\"x\"]", 2), ValidationError);
});

test("a single query vector is wrapped and several are kept", () => {
  assert.deepEqual(parseEmbeddings("[1,2]", 2), [[1, 2]]);
  assert.deepEqual(parseEmbeddings("[[1,2],[3,4]]", 2), [
    [1, 2],
    [3, 4],
  ]);
});

test("native import arrays must agree in length", () => {
  const payload = normalizeImport(
    { ids: ["a", "b"], embeddings: [[1, 2], [3, 4]], documents: ["x", null] },
    2,
  );
  assert.deepEqual(payload.ids, ["a", "b"]);
  assert.equal(payload.generated, 0);

  assert.throws(
    () => normalizeImport({ ids: ["a"], embeddings: [[1, 2], [3, 4]] }, 2),
    ValidationError,
  );
});

test("record imports generate missing ids and preserve metadata", () => {
  const payload = normalizeImport(
    [{ embedding: [1, 2], document: "hello", metadata: { k: "v" } }],
    2,
  );
  assert.equal(payload.ids.length, 1);
  assert.equal(payload.generated, 1);
  assert.deepEqual(payload.metadatas, [{ k: "v" }]);
  assert.deepEqual(payload.documents, ["hello"]);
});

test("duplicate ids are refused before a request is sent", () => {
  assert.throws(
    () => normalizeImport({ ids: ["a", "a"], embeddings: [[1], [2]] }, 1),
    ValidationError,
  );
});

test("metadata is flat and ids are de-duplicated", () => {
  assert.deepEqual(parseMetadata('{"a":1,"b":true,"c":null}'), { a: 1, b: true, c: null });
  assert.throws(() => parseMetadata('{"a":{"nested":true}}'), ValidationError);
  assert.deepEqual(parseIdList(" a, b\n a\n\n"), ["a", "b"]);
});

test("numeric fields are bounded", () => {
  assert.equal(parsePositiveInt("25", "limit"), 25);
  assert.throws(() => parsePositiveInt("0", "limit"), ValidationError);
  assert.throws(() => parsePositiveInt("10001", "limit", { max: 10_000 }), ValidationError);
  assert.equal(parsePositiveInt("", "limit", { fallback: 50 }), 50);
});
