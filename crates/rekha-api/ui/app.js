import * as api from "./api.js";
import { setIdentity, setNamespace, setReady, state, resetNamespace } from "./store.js";
import { onRoute, parseHash } from "./router.js";
import { badge, field, h, mount, openDialog } from "./ui.js";
import { roleLabel } from "./format.js";
import { overviewView } from "./views/overview.js";
import { clusterView } from "./views/cluster.js";
import { collectionsView } from "./views/collections.js";
import { collectionView } from "./views/collection.js";
import { diagnosticsView } from "./views/diagnostics.js";

const THEME_STORAGE = "rekha.theme";
const root = document.getElementById("app");
let currentView = null;
let unsubscribeRoute = null;
let topbar = null;
let refreshTimer = null;
let topbarOffline = false;

function getTheme() {
  try {
    return localStorage.getItem(THEME_STORAGE) || "system";
  } catch {
    return "system";
  }
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme === "system" ? "" : theme;
  document.documentElement.dataset.themeChoice = theme;
  try {
    localStorage.setItem(THEME_STORAGE, theme);
  } catch {
    // ignore
  }
}

function cycleTheme() {
  const order = ["system", "light", "dark"];
  const next = order[(order.indexOf(getTheme()) + 1) % order.length];
  applyTheme(next);
  updateThemeButton();
}

function updateThemeButton() {
  const button = document.getElementById("theme-toggle");
  if (button) button.textContent = `Theme: ${getTheme()}`;
}

async function boot() {
  applyTheme(getTheme());
  let ready = null;
  try {
    ready = await api.ready();
    if (ready.body) setReady(ready.body);
  } catch (error) {
    renderLogin(error);
    return;
  }

  // Probe only when there is a key to probe with. Calling /whoami with no key
  // on a protected node logs a 401 in the browser console for every first
  // visit; open-mode deployments can still connect by submitting an empty key.
  if (!api.getApiKey()) {
    renderLogin();
    return;
  }
  try {
    const me = await api.whoami();
    setIdentity(me);
    renderApp();
  } catch (error) {
    if (error.status === 401) {
      api.clearApiKey();
      renderLogin(new Error("The stored key was rejected. Sign in with a current key."));
    } else {
      renderLogin(error);
    }
  }
}

function renderLogin(error = null) {
  destroyView();
  if (refreshTimer) {
    window.clearInterval(refreshTimer);
    refreshTimer = null;
  }
  if (unsubscribeRoute) {
    unsubscribeRoute();
    unsubscribeRoute = null;
  }
  const ready = state.ready;
  const cluster = ready?.cluster ?? null;
  const keyInput = h("input", {
    class: "input",
    type: "password",
    autocomplete: "current-password",
    placeholder: "API key",
    "aria-label": "API key",
    value: api.getApiKey(),
  });
  const form = h(
    "form",
    {
      class: "login-form",
      on: {
        submit: async (event) => {
          event.preventDefault();
          const submit = form.querySelector("button[type=submit]");
          submit.disabled = true;
          submit.textContent = "Connecting…";
          errorBox.hidden = true;
          api.setApiKey(keyInput.value);
          try {
            const me = await api.whoami();
            setIdentity(me);
            renderApp();
          } catch (loginError) {
            if (loginError.status === 401) api.clearApiKey();
            errorBox.textContent =
              loginError.status === 401
                ? "That key was rejected. Check the bootstrap key or ask an administrator for a key."
                : loginError.message;
            errorBox.hidden = false;
            keyInput.focus();
            keyInput.select();
          } finally {
            submit.disabled = false;
            submit.textContent = "Connect";
          }
        },
      },
    },
    field({
      label: "API key",
      control: keyInput,
      hint: "Sent as x-chroma-token over this same origin. Stored in this tab only.",
    }),
    h("div", { class: "login-actions" }, h("button", { class: "btn btn-primary", type: "submit" }, "Connect")),
  );
  const errorBox = h("div", { class: "form-error", role: "alert", hidden: !error });
  if (error) errorBox.textContent = error.message;

  mount(
    root,
    h(
      "div",
      { class: "login-page" },
      h(
        "div",
        { class: "login-card" },
        h("h1", { class: "sr-only" }, "RekhaDB sign in"),
        h(
          "div",
          { class: "brand brand-large" },
          h("span", { class: "brand-mark", "aria-hidden": "true" }, "R"),
          h("div", {}, h("div", { class: "brand-name" }, "RekhaDB"), h("div", { class: "brand-sub" }, "Operator console")),
        ),
        h(
          "div",
          { class: "login-status" },
          badge(ready?.body?.ready === true ? "ok" : "danger", ready?.body?.ready === true ? "node ready" : "node not ready"),
          cluster
            ? h("span", { class: "muted" }, `node ${cluster.node_id} · ${roleLabel(cluster.role)} · leader ${cluster.leader ?? "none"}`)
            : h("span", { class: "muted" }, "single-node mode"),
        ),
        form,
        h(
          "p",
          { class: "login-note" },
          "The key is never placed in a URL and is cleared when this tab closes. Use a read-only key when you only need to inspect a cluster.",
        ),
      ),
    ),
  );
  keyInput.focus();
}

function renderApp() {
  destroyView();
  topbarOffline = false;
  if (refreshTimer) {
    window.clearInterval(refreshTimer);
    refreshTimer = null;
  }
  if (unsubscribeRoute) {
    unsubscribeRoute();
    unsubscribeRoute = null;
  }
  const main = h("main", { id: "main", class: "main", tabindex: "-1" });
  topbar = h("div", { class: "topbar-status" });
  const nav = h(
    "nav",
    { class: "nav", "aria-label": "Primary" },
    navLink("Overview", "#/overview", "overview"),
    navLink("Cluster", "#/cluster", "cluster"),
    navLink("Collections", "#/collections", "collections"),
    navLink("Diagnostics", "#/diagnostics", "diagnostics"),
  );
  const namespaceButton = h(
    "button",
    { class: "namespace-button", type: "button", onClick: openNamespaceDialog },
    h("span", { class: "namespace-label" }, "Namespace"),
    h("span", { class: "namespace-value" }, namespaceText()),
  );

  mount(
    root,
    h(
      "div",
      { class: "shell" },
      h(
        "aside",
        { class: "sidebar" },
        h(
          "div",
          { class: "brand" },
          h("span", { class: "brand-mark", "aria-hidden": "true" }, "R"),
          h(
            "div",
            {},
            h("div", { class: "brand-name" }, "RekhaDB"),
            h("div", { class: "brand-sub" }, "Operator console"),
          ),
        ),
        namespaceButton,
        nav,
        h(
          "div",
          { class: "sidebar-footer" },
          h("button", { id: "theme-toggle", class: "btn btn-ghost btn-small", type: "button", onClick: cycleTheme }, `Theme: ${getTheme()}`),
          h(
            "button",
            {
              class: "btn btn-ghost btn-small",
              type: "button",
              onClick: () => {
                api.clearApiKey();
                window.dispatchEvent(new CustomEvent("rekha:logout"));
              },
            },
            "Log out",
          ),
        ),
      ),
      h(
        "div",
        { class: "content" },
        h(
          "header",
          { class: "topbar" },
          topbar,
          h(
            "div",
            { class: "topbar-actions" },
            h("span", { class: "muted small" }, namespaceText()),
            h("button", { class: "btn btn-secondary btn-small", type: "button", onClick: refreshTopbar }, "Refresh"),
          ),
        ),
        main,
      ),
    ),
  );

  updateTopbar();
  if (refreshTimer) window.clearInterval(refreshTimer);
  refreshTimer = window.setInterval(() => {
    if (!document.hidden) refreshTopbar();
  }, 10_000);

  unsubscribeRoute = onRoute((route) => mountRoute(route, main));
  const initial = parseHash();
  if (!window.location.hash) window.location.hash = "#/overview";
  else mountRoute(initial, main);
}

function navLink(label, href, name) {
  return h(
    "a",
    {
      class: "nav-link",
      href,
      dataset: { route: name },
      on: {
        click: () => {
          // The hashchange handler does the work; this only closes a mobile
          // drawer when the layout has one.
          document.body.classList.remove("nav-open");
        },
      },
    },
    label,
  );
}

function namespaceText() {
  const namespace = state.namespace ?? state.defaultNamespace;
  return namespace ? `${namespace.tenant} / ${namespace.database}` : "—";
}

function updateTopbar() {
  if (!topbar) return;
  const ready = state.ready;
  const cluster = ready?.cluster ?? null;
  const ok = !topbarOffline && ready?.ready === true;
  const items = [
    badge(
      topbarOffline ? "danger" : ok ? "ok" : "danger",
      topbarOffline ? "unreachable" : ok ? "ready" : "not ready",
    ),
    cluster
      ? h("span", {}, `node ${cluster.node_id}`)
      : h("span", { class: "muted" }, "single-node"),
    cluster ? h("span", {}, roleLabel(cluster.role)) : null,
    cluster ? h("span", {}, `leader ${cluster.leader ?? "none"}`) : null,
    cluster ? h("span", { class: "muted" }, `term ${cluster.term}`) : null,
  ];
  mount(topbar, ...items.filter(Boolean));
  const active = routeName(parseHash());
  document.querySelectorAll(".nav-link").forEach((link) => {
    const isActive = link.dataset.route === active;
    link.classList.toggle("nav-link-active", isActive);
    if (isActive) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
}

async function refreshTopbar() {
  try {
    const ready = await api.ready();
    topbarOffline = false;
    if (ready.body) setReady(ready.body);
  } catch {
    topbarOffline = true;
  }
  updateTopbar();
}

function routeName(route) {
  if (route.name === "collection") return "collections";
  return route.name;
}

function mountRoute(route, main) {
  destroyView();
  updateTopbar();
  main.replaceChildren();
  if (route.name === "overview") currentView = overviewView(main);
  else if (route.name === "cluster") currentView = clusterView(main);
  else if (route.name === "collections") currentView = collectionsView(main);
  else if (route.name === "collection") currentView = collectionView(main, route.id);
  else if (route.name === "diagnostics") currentView = diagnosticsView(main);
  else {
    mount(
      main,
      h(
        "div",
        { class: "empty-state" },
        h("div", { class: "empty-title" }, "Page not found"),
        h("div", { class: "empty-description" }, route.path ?? window.location.hash),
        h("div", { class: "empty-action" }, h("a", { class: "btn btn-secondary", href: "#/overview" }, "Back to overview")),
      ),
    );
  }
  // Route changes replace the document's main content; move focus there so a
  // keyboard or screen-reader user is not left on a removed element.
  main.focus({ preventScroll: true });
}

function destroyView() {
  if (currentView?.destroy) currentView.destroy();
  currentView = null;
}

function openNamespaceDialog() {
  const current = state.namespace ?? state.defaultNamespace ?? { tenant: "default_tenant", database: "default_database" };
  const tenant = h("input", { class: "input", type: "text", value: current.tenant, autocomplete: "off" });
  const database = h("input", {
    class: "input",
    type: "text",
    value: current.database,
    autocomplete: "off",
    list: "database-options",
  });
  const options = h("datalist", { id: "database-options" });
  const loadDatabases = async () => {
    options.replaceChildren();
    try {
      const rows = await api.listDatabases(tenant.value.trim());
      for (const row of rows) options.append(h("option", { value: row.name }));
    } catch {
      // A tenant with no list permission or no databases still accepts a typed
      // name; this is an autocomplete, not a validation gate.
    }
  };
  tenant.addEventListener("change", loadDatabases);
  loadDatabases();

  openDialog({
    title: "Namespace",
    body: h(
      "div",
      { class: "stack" },
      h(
        "p",
        { class: "muted" },
        "Collections live inside a tenant and database. The default comes from this node's configuration; a typed tenant is accepted if it exists.",
      ),
      h(
        "div",
        { class: "form-grid" },
        field({ label: "Tenant", control: tenant }),
        field({ label: "Database", control: database, hint: "Suggestions load for the tenant." }),
      ),
      options,
    ),
    actions: [
      {
        label: "Use this namespace",
        variant: "primary",
        onClick: (modal) => {
          const nextTenant = tenant.value.trim();
          const nextDatabase = database.value.trim();
          if (!nextTenant || !nextDatabase) {
            modal.setError("tenant and database are required");
            return false;
          }
          setNamespace({ tenant: nextTenant, database: nextDatabase });
          window.location.hash = "#/collections";
          window.location.reload();
          return true;
        },
      },
      {
        label: "Use default",
        variant: "secondary",
        onClick: () => {
          resetNamespace();
          window.location.reload();
          return true;
        },
      },
      { label: "Cancel", variant: "ghost", onClick: () => true },
    ],
  });
  tenant.focus();
  tenant.select();
}

window.addEventListener("rekha:unauthorized", () => {
  // Several requests can fail together. Only the first one needs to tear the
  // shell down; later events must not wipe a key the operator has retyped.
  if (state.me === null && document.querySelector(".login-page")) return;
  api.clearApiKey();
  setIdentity(null);
  renderLogin(new Error("The API key expired or was revoked. Sign in again."));
});

window.addEventListener("rekha:logout", () => {
  api.clearApiKey();
  setIdentity(null);
  renderLogin();
});

boot();
