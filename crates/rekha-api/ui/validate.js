// Input validation and import normalization. Kept free of DOM access so the
// rules that protect a write can be tested directly.

export const MAX_BATCH = 10_000;

export class ValidationError extends Error {
  constructor(message, field = null) {
    super(message);
    this.name = "ValidationError";
    this.field = field;
  }
}

/// `crypto.randomUUID` is only exposed in secure contexts, and a database UI is
/// routinely opened over plain HTTP on a lab network. Keep a fallback so
/// importing records without ids still works there.
export function newId() {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `id-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

function fail(message, field) {
  throw new ValidationError(message, field);
}

export function parseJson(text, label = "JSON") {
  try {
    return JSON.parse(text);
  } catch (error) {
    fail(`${label} is not valid JSON: ${error.message}`);
  }
}

export function parseObject(text, label = "JSON object") {
  const value = parseJson(text, label);
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    fail(`${label} must be a JSON object`);
  }
  return value;
}

export function parseEmbedding(text, dimension, label = "embedding") {
  const value = parseJson(text, label);
  if (!Array.isArray(value) || value.length === 0) {
    fail(`${label} must be a non-empty JSON array of numbers`);
  }
  return validateVector(value, dimension, label);
}

export function parseEmbeddings(text, dimension, label = "query embeddings") {
  const value = parseJson(text, label);
  if (!Array.isArray(value) || value.length === 0) {
    fail(`${label} must be a non-empty JSON array`);
  }
  const vectors = Array.isArray(value[0]) ? value : [value];
  if (vectors.length === 0) fail(`${label} must contain at least one vector`);
  if (vectors.length > MAX_BATCH) fail(`${label} exceeds ${MAX_BATCH} vectors`);
  return vectors.map((vector, index) => {
    if (!Array.isArray(vector) || vector.length === 0) {
      fail(`${label}[${index}] must be a non-empty array of numbers`);
    }
    return validateVector(vector, dimension, `${label}[${index}]`);
  });
}

function validateVector(vector, dimension, label) {
  for (let i = 0; i < vector.length; i += 1) {
    if (typeof vector[i] !== "number" || !Number.isFinite(vector[i])) {
      fail(`${label}[${i}] must be a finite number`);
    }
  }
  if (dimension && vector.length !== dimension) {
    fail(`${label} has ${vector.length} dimensions, collection expects ${dimension}`);
  }
  return vector;
}

export function parseMetadata(text, label = "metadata") {
  if (text.trim() === "") return null;
  const value = parseObject(text, label);
  for (const [key, item] of Object.entries(value)) {
    if (item === null) continue;
    if (["string", "number", "boolean"].includes(typeof item)) continue;
    fail(`${label}.${key} must be a string, number, boolean, or null`);
  }
  return value;
}

export function parseWhere(text, label = "where filter") {
  if (text.trim() === "") return null;
  return parseObject(text, label);
}

export function parseWhereDocument(text) {
  if (text.trim() === "") return null;
  return parseObject(text, "where_document filter");
}

export function parseIdList(text) {
  if (text.trim() === "") return [];
  const ids = text
    .split(/[\n,]+/)
    .map((value) => value.trim())
    .filter(Boolean);
  return [...new Set(ids)];
}

export function parsePositiveInt(text, label, { min = 1, max = 10_000, fallback = null } = {}) {
  if (text === "" || text === null || text === undefined) {
    if (fallback !== null) return fallback;
    fail(`${label} is required`);
  }
  const value = Number(text);
  if (!Number.isInteger(value) || value < min || value > max) {
    fail(`${label} must be an integer between ${min} and ${max}`);
  }
  return value;
}

export function assertUniqueIds(ids) {
  if (new Set(ids).size !== ids.length) {
    fail("ids must be unique within a batch");
  }
}

function asId(value, index) {
  if (value === null || value === undefined || value === "") {
    fail(`record ${index + 1} has no id`);
  }
  if (typeof value !== "string" && typeof value !== "number") {
    fail(`record ${index + 1} id must be a string`);
  }
  return String(value);
}

function asDocument(value, index) {
  if (value === null || value === undefined) return null;
  if (typeof value !== "string") fail(`record ${index + 1} document must be a string or null`);
  return value;
}

function asMetadata(value, index) {
  if (value === null || value === undefined) return null;
  if (typeof value !== "object" || Array.isArray(value)) {
    fail(`record ${index + 1} metadata must be a JSON object or null`);
  }
  for (const [key, item] of Object.entries(value)) {
    if (item === null) continue;
    if (["string", "number", "boolean"].includes(typeof item)) continue;
    fail(`record ${index + 1} metadata.${key} must be a string, number, boolean, or null`);
  }
  return value;
}

/// Accept both shapes the API speaks:
///
///   { ids, embeddings, metadatas, documents }        // native parallel arrays
///   [{ id, embedding, metadata, document }, ...]     // easier to hand-edit
///
/// The second is normalized into the first before any request is sent. Missing
/// ids are generated, because an import should not require inventing UUIDs by
/// hand.
export function normalizeImport(payload, dimension) {
  let ids;
  let embeddings;
  let metadatas;
  let documents;
  let generated = 0;

  if (Array.isArray(payload)) {
    if (payload.length === 0) fail("import contains no records");
    ids = [];
    embeddings = [];
    metadatas = [];
    documents = [];
    payload.forEach((record, index) => {
      if (record === null || typeof record !== "object" || Array.isArray(record)) {
        fail(`record ${index + 1} must be an object`);
      }
      let id = record.id;
      if (id === null || id === undefined || id === "") {
        id = newId();
        generated += 1;
      }
      ids.push(asId(id, index));
      if (!Array.isArray(record.embedding)) {
        fail(`record ${index + 1} must have an embedding array`);
      }
      embeddings.push(validateVector(record.embedding, dimension, `record ${index + 1} embedding`));
      metadatas.push(asMetadata(record.metadata, index));
      documents.push(asDocument(record.document, index));
    });
  } else if (payload !== null && typeof payload === "object") {
    if (!Array.isArray(payload.ids) || !Array.isArray(payload.embeddings)) {
      fail("import object must contain ids and embeddings arrays");
    }
    ids = payload.ids.map(asId);
    embeddings = payload.embeddings.map((vector, index) => {
      if (!Array.isArray(vector)) fail(`embeddings[${index}] must be an array`);
      return validateVector(vector, dimension, `embeddings[${index}]`);
    });
    if (payload.metadatas !== undefined && payload.metadatas !== null) {
      if (!Array.isArray(payload.metadatas)) fail("metadatas must be an array");
      metadatas = payload.metadatas.map(asMetadata);
    } else {
      metadatas = ids.map(() => null);
    }
    if (payload.documents !== undefined && payload.documents !== null) {
      if (!Array.isArray(payload.documents)) fail("documents must be an array");
      documents = payload.documents.map(asDocument);
    } else {
      documents = ids.map(() => null);
    }
  } else {
    fail("import must be an object or an array of records");
  }

  if (ids.length === 0) fail("import contains no records");
  if (ids.length > MAX_BATCH) fail(`import exceeds the maximum batch of ${MAX_BATCH}`);
  if (embeddings.length !== ids.length) fail("ids and embeddings must have the same length");
  if (metadatas.length !== ids.length) fail("metadatas and ids must have the same length");
  if (documents.length !== ids.length) fail("documents and ids must have the same length");
  assertUniqueIds(ids);

  return { ids, embeddings, metadatas, documents, generated };
}
