import test from "node:test";
import assert from "node:assert/strict";

import { parseHash } from "../router.js";

test("known routes parse", () => {
  assert.deepEqual(parseHash(""), { name: "overview" });
  assert.deepEqual(parseHash("#/overview"), { name: "overview" });
  assert.deepEqual(parseHash("#/cluster"), { name: "cluster" });
  assert.deepEqual(parseHash("#/collections"), { name: "collections" });
  assert.deepEqual(parseHash("#/diagnostics"), { name: "diagnostics" });
});

test("a collection route decodes its id", () => {
  assert.deepEqual(parseHash("#/collections/abc%20def"), {
    name: "collection",
    id: "abc def",
  });
});

test("an unknown route is not silently treated as overview", () => {
  assert.equal(parseHash("#/nope").name, "notFound");
});
