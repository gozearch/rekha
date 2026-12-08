import * as api from "../api.js";
import { canDo, resetNamespace, state } from "../store.js";
import {
  card,
  field,
  h,
  jsonBlock,
  kv,
  mount,
  openDialog,
  sectionHeader,
  table,
  toast,
} from "../ui.js";
import { permissionText } from "../authz.js";

export function diagnosticsView(container) {
  let disposed = false;
  let snapshot = null;

  async function load() {
    const requests = {
      health: api.health().catch((error) => ({ error })),
      ready: api.ready().catch((error) => ({ error })),
      membership: canDo("cluster.read") ? api.membership().catch((error) => ({ error })) : null,
      placement: canDo("cluster.read") ? api.placement().catch((error) => ({ error })) : null,
    };
    const entries = await Promise.all(
      Object.entries(requests).map(async ([key, promise]) => [key, promise ? await promise : null]),
    );
    if (disposed) return;
    snapshot = Object.fromEntries(entries);
    render();
  }

  function render() {
    const ready = snapshot?.ready;
    const membership = snapshot?.membership;
    const placement = snapshot?.placement;
    const permissions = state.me?.permissions ?? [];
    const membershipJson = membership?.error ? { error: membership.error.message } : membership;
    const placementJson = placement?.error ? { error: placement.error.message } : placement;

    mount(
      container,
      sectionHeader(
        "Diagnostics",
        "Raw node state, permissions, and connection controls.",
        h("div", { class: "section-actions" }, h("button", { class: "btn btn-secondary", type: "button", onClick: load }, "Refresh")),
      ),
      h(
        "div",
        { class: "two-col" },
        card(
          "Connection",
          h(
            "div",
            { class: "stack" },
            kv([
              ["Origin", window.location.origin],
              ["Namespace", `${state.namespace?.tenant ?? "—"} / ${state.namespace?.database ?? "—"}`],
              ["User", state.me?.user_name ?? "—"],
              ["Key id", state.me?.key_id ?? "—"],
              ["Node", ready?.body?.cluster?.node_id ?? "—"],
            ]),
            h(
              "div",
              { class: "row-actions" },
              h("button", { class: "btn btn-secondary", type: "button", onClick: switchNode }, "Switch node"),
              h("button", { class: "btn btn-secondary", type: "button", onClick: () => { resetNamespace(); window.location.reload(); } }, "Use default namespace"),
              h("button", { class: "btn btn-danger-ghost", type: "button", onClick: logout }, "Log out"),
            ),
          ),
        ),
        card(
          "Health",
          h(
            "div",
            { class: "stack" },
            kv([
              ["GET /health", snapshot?.health?.ok ? `HTTP ${snapshot.health.status}` : "unreachable"],
              ["GET /ready", ready?.ok ? `HTTP ${ready.status}` : `HTTP ${ready?.status ?? "unreachable"}`],
              ["Readiness body", ready?.body?.ready === true ? "ready" : "not ready"],
              ["Durability", ready?.body?.durability ?? "—"],
            ]),
            ready?.body?.error ? h("p", { class: "callout callout-danger" }, ready.body.error) : null,
          ),
        ),
      ),
      card(
        "Permissions",
        permissions.length
          ? table({
              caption: "Permissions held by the active API key",
              columns: [
                { label: "Action", render: (row) => h("code", {}, row.action) },
                {
                  label: "Tenant",
                  render: (row) => row.tenant ?? h("span", { class: "muted" }, "all"),
                },
                {
                  label: "Database",
                  render: (row) => row.database ?? h("span", { class: "muted" }, "all"),
                },
                {
                  label: "Summary",
                  render: (row) => h("span", { class: "muted" }, permissionText(row)),
                },
              ],
              rows: permissions,
            })
          : h("p", { class: "muted" }, "No permissions were reported for this key."),
      ),
      card(
        "Raw responses",
        h(
          "div",
          { class: "stack" },
          h("h3", {}, "/ready"),
          jsonBlock(ready?.body ?? ready ?? null, { title: "ready", downloadName: "ready.json" }),
          h("h3", {}, "/api/v2/cluster/membership"),
          jsonBlock(membershipJson ?? null, { title: "membership", downloadName: "membership.json" }),
          h("h3", {}, "/api/v2/cluster/placement"),
          jsonBlock(placementJson ?? null, { title: "placement", downloadName: "placement.json" }),
        ),
      ),
    );
  }

  function switchNode() {
    const input = h("input", {
      class: "input",
      type: "url",
      placeholder: "http://127.0.0.1:8002",
      "aria-label": "Node base URL",
    });
    openDialog({
      title: "Switch node",
      body: h(
        "div",
        { class: "stack" },
        h(
          "p",
          { class: "muted" },
          "The API key is stored per origin, so you will sign in again on the other node. Writes are forwarded to the leader, so any node can serve this UI.",
        ),
        field({ label: "Node URL", control: input, hint: "Scheme and host, optionally a port. Paths are ignored." }),
      ),
      actions: [
        {
          label: "Open",
          variant: "primary",
          onClick: (modal) => {
            try {
              const raw = input.value.trim();
              const url = new URL(/^[a-z]+:\/\//i.test(raw) ? raw : `http://${raw}`);
              if (!["http:", "https:"].includes(url.protocol)) throw new Error("use http or https");
              window.location.href = `${url.origin}/ui/`;
              return true;
            } catch (error) {
              modal.setError(`Not a valid node URL: ${error.message}`);
              return false;
            }
          },
        },
        { label: "Cancel", variant: "ghost", onClick: () => true },
      ],
    });
    input.focus();
  }

  function logout() {
    api.clearApiKey();
    window.dispatchEvent(new CustomEvent("rekha:logout"));
    toast("Logged out", "ok");
  }

  load();

  return {
    destroy() {
      disposed = true;
    },
  };
}
