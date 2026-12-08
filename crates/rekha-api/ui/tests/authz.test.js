import test from "node:test";
import assert from "node:assert/strict";

import { can, canAny, permissionText } from "../authz.js";

const permissions = [
  { action: "collection.list", tenant: null, database: null },
  { action: "record.add", tenant: "t1", database: null },
  { action: "record.query", tenant: "t1", database: "d1" },
];

test("wildcard and unscoped permissions allow every namespace", () => {
  assert.equal(can([{ action: "*", tenant: null, database: null }], "collection.delete", "x", "y"), true);
  assert.equal(can(permissions, "collection.list", "anything", "anything"), true);
});

test("a tenant-scoped permission applies to every database in that tenant", () => {
  assert.equal(can(permissions, "record.add", "t1", "d1"), true);
  assert.equal(can(permissions, "record.add", "t1", "d2"), true);
  assert.equal(can(permissions, "record.add", "t2", "d1"), false);
});

test("a database-scoped permission is narrower than the tenant", () => {
  assert.equal(can(permissions, "record.query", "t1", "d1"), true);
  assert.equal(can(permissions, "record.query", "t1", "d2"), false);
});

test("any-of and summaries", () => {
  assert.equal(canAny(permissions, ["nope", "collection.list"], "t1", "d1"), true);
  assert.equal(permissionText(permissions[1]), "record.add · t1/*");
});
