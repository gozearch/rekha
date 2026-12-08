// The HTTP client. It is deliberately small: one fetch path, one error shape,
// and a namespace-aware URL builder. No retries are hidden here, because an
// `add` is not idempotent and a silent retry can duplicate or misreport a write.

const API_ROOT = new URL("../api/v2/", document.baseURI);
const ROOT = new URL("../../", API_ROOT);

const KEY_STORAGE = "rekha.apiKey";

function readStoredKey() {
  try {
    return sessionStorage.getItem(KEY_STORAGE) || "";
  } catch {
    // Storage can be disabled; the key then lives in memory for this page.
    return "";
  }
}

let apiKey = readStoredKey();

export class ApiError extends Error {
  constructor(message, { status = 0, body = null, leader = null, url = "" } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.body = body;
    this.leader = leader;
    this.url = url;
  }
}

export function getApiKey() {
  return apiKey;
}

export function setApiKey(value) {
  apiKey = value.trim();
  try {
    if (apiKey) sessionStorage.setItem(KEY_STORAGE, apiKey);
    else sessionStorage.removeItem(KEY_STORAGE);
  } catch {
    // The in-memory copy still authenticates this page.
  }
}

export function clearApiKey() {
  apiKey = "";
  try {
    sessionStorage.removeItem(KEY_STORAGE);
  } catch {
    // ignore
  }
}

function encode(value) {
  return encodeURIComponent(String(value));
}

function errorMessage(body, status) {
  if (body && typeof body === "object") {
    if (typeof body.error === "string" && body.error) return body.error;
    if (body.apply_failure) return "this node could not apply a committed log entry";
  }
  if (typeof body === "string" && body.trim()) return body.trim();
  if (status === 401) return "authentication failed";
  if (status === 403) return "the API key lacks the required permission";
  return `request failed with HTTP ${status}`;
}

async function request(path, { method = "GET", body, root = false, auth = true, quietUnauthorized = false } = {}) {
  const url = new URL(path, root ? ROOT : API_ROOT);
  const headers = { accept: "application/json" };
  if (body !== undefined) headers["content-type"] = "application/json";
  if (auth && apiKey) headers["x-chroma-token"] = apiKey;

  let response;
  try {
    response = await fetch(url, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      credentials: "omit",
      cache: "no-store",
      signal: AbortSignal.timeout?.(60_000),
    });
  } catch (error) {
    throw new ApiError(`network error: ${error.message}`, { url: String(url) });
  }

  const text = await response.text();
  let parsed = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = text;
    }
  }

  if (!response.ok) {
    if (response.status === 401 && !quietUnauthorized) {
      window.dispatchEvent(new CustomEvent("rekha:unauthorized"));
    }
    throw new ApiError(errorMessage(parsed, response.status), {
      status: response.status,
      body: parsed,
      leader: response.headers.get("x-rekha-leader"),
      url: String(url),
    });
  }
  return { body: parsed, status: response.status, headers: response.headers };
}

export async function whoami() {
  return (await request("auth/whoami", { quietUnauthorized: true })).body;
}

export async function ready() {
  // `/ready` uses 503 for "not ready", and that body is the diagnosis. Do not
  // turn it into a thrown error before the UI can show it.
  const url = new URL("ready", ROOT);
  let response;
  try {
    response = await fetch(url, {
      headers: { accept: "application/json" },
      credentials: "omit",
      cache: "no-store",
      signal: AbortSignal.timeout?.(10_000),
    });
  } catch (error) {
    throw new ApiError(`network error: ${error.message}`, { url: String(url) });
  }
  const text = await response.text();
  let body = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = text;
  }
  return { ok: response.ok, status: response.status, body };
}

export async function health() {
  const url = new URL("health", ROOT);
  const response = await fetch(url, {
    headers: { accept: "application/json" },
    credentials: "omit",
    cache: "no-store",
    signal: AbortSignal.timeout?.(10_000),
  });
  return { ok: response.ok, status: response.status };
}

export async function membership() {
  return (await request("cluster/membership")).body;
}

export async function placement() {
  return (await request("cluster/placement")).body;
}

export async function listNativeCollections() {
  return (await request("collections")).body;
}

export async function listChromaCollections(namespace) {
  return (await request(namespacePath(namespace, "collections"))).body;
}

export async function getChromaCollection(namespace, id) {
  return (await request(`${namespacePath(namespace, "collections")}/${encode(id)}`)).body;
}

export async function createCollection(namespace, { name, dimension, distance, partitioned }) {
  const body = {
    name,
    dimension,
    configuration: { hnsw: { space: distance } },
    get_or_create: false,
  };
  if (partitioned) body.partitioned = true;
  return (await request(namespacePath(namespace, "collections"), { method: "POST", body })).body;
}

export async function deleteCollection(namespace, id) {
  return (await request(`${namespacePath(namespace, "collections")}/${encode(id)}`, { method: "DELETE" })).body;
}

export async function count(namespace, id) {
  return (await request(`${namespacePath(namespace, "collections")}/${encode(id)}/count`)).body;
}

export async function listDatabases(tenant) {
  return (await request(`tenants/${encode(tenant)}/databases`)).body;
}

export async function getRecords(namespace, id, body) {
  return (await request(`${namespacePath(namespace, "collections")}/${encode(id)}/get`, { method: "POST", body })).body;
}

export async function addRecords(namespace, id, body) {
  return (await request(`${namespacePath(namespace, "collections")}/${encode(id)}/add`, { method: "POST", body })).body;
}

export async function upsertRecords(namespace, id, body) {
  return (await request(`${namespacePath(namespace, "collections")}/${encode(id)}/upsert`, { method: "POST", body })).body;
}

export async function updateRecords(namespace, id, body) {
  return (await request(`${namespacePath(namespace, "collections")}/${encode(id)}/update`, { method: "POST", body })).body;
}

export async function deleteRecords(namespace, id, body) {
  return (await request(`${namespacePath(namespace, "collections")}/${encode(id)}/delete`, { method: "POST", body })).body;
}

export async function queryRecords(namespace, id, body) {
  return (await request(`${namespacePath(namespace, "collections")}/${encode(id)}/query`, { method: "POST", body })).body;
}

function namespacePath(namespace, suffix) {
  return `tenants/${encode(namespace.tenant)}/databases/${encode(namespace.database)}/${suffix}`;
}

export function isPermissionError(error) {
  return error instanceof ApiError && error.status === 403;
}
