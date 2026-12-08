import { can } from "./authz.js";

const NAMESPACE_STORAGE = "rekha.namespace";

export const state = {
  me: null,
  ready: null,
  namespace: null,
  defaultNamespace: null,
  lastError: null,
};

export function setIdentity(me) {
  state.me = me;
}

export function setReady(ready) {
  state.ready = ready;
  const cluster = ready?.cluster ?? null;
  const tenant = ready?.tenant ?? state.defaultNamespace?.tenant ?? "default_tenant";
  const database = ready?.database ?? state.defaultNamespace?.database ?? "default_database";
  state.defaultNamespace = { tenant, database };
  if (!state.namespace) {
    state.namespace = storedNamespace() ?? { ...state.defaultNamespace };
  }
  // A node reports its own tenant/database; keep the selected namespace even if
  // it differs, but expose the default for the "use default" action.
  state.cluster = cluster;
}

function storedNamespace() {
  try {
    const raw = localStorage.getItem(NAMESPACE_STORAGE);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (typeof parsed?.tenant === "string" && typeof parsed?.database === "string") {
      return { tenant: parsed.tenant, database: parsed.database };
    }
  } catch {
    // A malformed value is not worth failing startup over; the default wins.
  }
  return null;
}

export function setNamespace(namespace) {
  state.namespace = { tenant: namespace.tenant, database: namespace.database };
  try {
    localStorage.setItem(NAMESPACE_STORAGE, JSON.stringify(state.namespace));
  } catch {
    // Storage can be disabled; the in-memory namespace still works.
  }
}

export function resetNamespace() {
  if (state.defaultNamespace) state.namespace = { ...state.defaultNamespace };
  try {
    localStorage.removeItem(NAMESPACE_STORAGE);
  } catch {
    // ignore
  }
}

export function isDefaultNamespace() {
  return Boolean(
    state.namespace &&
      state.defaultNamespace &&
      state.namespace.tenant === state.defaultNamespace.tenant &&
      state.namespace.database === state.defaultNamespace.database,
  );
}

export function canDo(action) {
  const namespace = state.namespace ?? state.defaultNamespace;
  return can(state.me?.permissions, action, namespace?.tenant, namespace?.database);
}

/// A mutation needs both the permission and a node that has not diverged. The
/// server returns 503 for data routes after an apply failure; hiding the
/// controls keeps an operator from composing a write that cannot commit.
export function canMutate(action) {
  if (state.ready?.apply_failure) return false;
  if (state.ready?.ready === false) return false;
  return canDo(action);
}
