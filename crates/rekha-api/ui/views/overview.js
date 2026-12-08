import * as api from "../api.js";
import { canDo, setReady } from "../store.js";
import { card, h, kv, link, mount, sectionHeader, stat, statusBadge } from "../ui.js";
import { formatCount, formatDuration, formatNumber, roleLabel } from "../format.js";

export function overviewView(container) {
  let timer = null;
  let disposed = false;

  async function load() {
    if (disposed) return;
    try {
      const ready = await api.ready();
      if (disposed) return;
      if (ready.body) setReady(ready.body);
      const membership = canDo("cluster.read") ? await safeMembership() : null;
      if (disposed) return;
      render(ready, membership);
    } catch (error) {
      if (!disposed) mount(container, sectionHeader("Overview"), errorBanner(error, () => load()));
    }
  }

  function safeMembership() {
    return api.membership().catch(() => null);
  }

  function render(ready, membership) {
    const body = ready.body ?? {};
    const cluster = body.cluster ?? null;
    const shards = body.shards ?? null;
    const voters = membership?.voters ?? [];
    const learners = membership?.learners ?? [];
    const warnings = [];

    if (!ready.ok || body.ready === false) {
      warnings.push(
        card(
          "Not ready",
          h(
            "div",
            { class: "stack" },
            h("p", {}, body.error ?? "This node reports that it cannot serve writes."),
            body.apply_failure
              ? h(
                  "div",
                  { class: "callout callout-danger" },
                  h("strong", {}, "Apply failure"),
                  h(
                    "p",
                    {},
                    `group ${body.apply_failure.group ?? "—"} · role ${
                      body.apply_failure.role ?? "—"
                    } · collection ${body.apply_failure.collection ?? "—"} · index ${
                      body.apply_failure.index ?? "—"
                    }`,
                  ),
                  h("p", {}, body.apply_failure.error ?? ""),
                )
              : null,
            body.bootstrap_ready === false
              ? h("p", {}, "Bootstrap credentials have not finished applying.")
              : null,
          ),
          { class: "card-danger" },
        ),
      );
    }

    if (shards?.without_leader?.length) {
      warnings.push(
        h(
          "div",
          { class: "callout callout-warning" },
          h("strong", {}, "Shards without a leader"),
          h("p", {}, `This node has no leader for shard(s) ${shards.without_leader.join(", ")}.`),
        ),
      );
    }

    if (body.ready !== false && cluster && cluster.leader === null) {
      warnings.push(
        h(
          "div",
          { class: "callout callout-warning" },
          h("strong", {}, "No metadata leader"),
          h("p", {}, "The cluster is mid-election; writes will be refused until a leader is elected."),
        ),
      );
    }

    const clusterCard = card(
      "Cluster",
      cluster
        ? h(
            "div",
            { class: "stack" },
            kv([
              ["Node", `${cluster.node_id} · ${roleLabel(cluster.role)}`],
              ["Leader", cluster.leader ?? "none"],
              ["Term", formatNumber(cluster.term)],
              ["Applied index", formatNumber(cluster.applied_index)],
              [
                "Quorum age",
                cluster.quorum_age_ms === null || cluster.quorum_age_ms === undefined
                  ? "not reported"
                  : formatDuration(cluster.quorum_age_ms),
              ],
            ]),
            h(
              "div",
              { class: "row-actions" },
              link("Open cluster detail →", "#/cluster", { class: "text-link" }),
            ),
          )
        : h("p", { class: "muted" }, "Single-node mode: no Raft group is configured."),
      {
        actions: link("Cluster", "#/cluster", { class: "text-link" }),
      },
    );

    const membershipCard = membership
      ? card(
          "Configured membership",
          h(
            "div",
            { class: "stack" },
            h(
              "p",
              { class: "muted" },
              `${voters.length} ${voters.length === 1 ? "voter" : "voters"}, ${learners.length} ${
                learners.length === 1 ? "learner" : "learners"
              }. A stopped node remains a voter until an explicit removal.`,
            ),
            h(
              "div",
              { class: "pill-row" },
              ...voters.map((node) =>
                h(
                  "span",
                  { class: `pill ${membership.leader === node ? "pill-accent" : ""}` },
                  `node ${node}${membership.leader === node ? " · leader" : ""}${
                    cluster?.node_id === node ? " · local" : ""
                  }`,
                ),
              ),
            ),
            learners.length
              ? h(
                  "div",
                  { class: "stack" },
                  ...learners.map((learner) =>
                    h(
                      "div",
                      { class: "row" },
                      h("span", {}, `learner ${learner.node}`),
                      h("span", { class: "muted" }, `lag ${learner.lag ?? "unknown"}`),
                    ),
                  ),
                )
              : h("p", { class: "muted" }, "No learners."),
          ),
        )
      : card(
          "Cluster detail",
          h("p", { class: "muted" }, "Cluster detail requires the cluster.read permission."),
        );

    mount(
      container,
      sectionHeader(
        "Overview",
        "Local readiness and the cluster state this node can see.",
        h(
          "div",
          { class: "section-actions" },
          h("span", { class: "last-updated" }, `updated ${new Date().toLocaleTimeString()}`),
          h(
            "button",
            { class: "btn btn-secondary", type: "button", onClick: load },
            "Refresh",
          ),
        ),
      ),
      ...warnings,
      h(
        "div",
        { class: "stats-grid" },
        stat(
          "Readiness",
          statusBadge(body.ready === true, body.ready === true ? "ready" : "not ready"),
          { hint: ready.ok ? "HTTP 200" : `HTTP ${ready.status}` },
        ),
        stat("Collections", formatCount(body.collections), {
          hint: "in this namespace",
        }),
        stat("Hosted shards", formatNumber(shards?.hosted ?? cluster?.hosted ?? 0), {
          hint: shards?.without_leader?.length
            ? `${shards.without_leader.length} without a leader`
            : "all have a leader",
        }),
        stat("Durability", body.durability ?? "—", {
          hint: body.bootstrap_ready === false ? "bootstrap not ready" : "reported by this node",
        }),
      ),
      h(
        "div",
        { class: "two-col" },
        clusterCard,
        card(
          "This node",
          h(
            "div",
            { class: "stack" },
            kv([
              ["Tenant", body.tenant ?? "—"],
              ["Database", body.database ?? "—"],
              ["Node id", cluster?.node_id ?? "—"],
              ["Role", roleLabel(cluster?.role)],
              ["Term", cluster?.term ?? "—"],
            ]),
            h(
              "div",
              { class: "row-actions" },
              link("Collections →", "#/collections", { class: "text-link" }),
              link("Diagnostics →", "#/diagnostics", { class: "text-link" }),
            ),
          ),
        ),
      ),
      membershipCard,
    );
  }

  load();
  timer = window.setInterval(() => {
    if (!document.hidden) load();
  }, 5000);

  return {
    destroy() {
      disposed = true;
      if (timer) window.clearInterval(timer);
    },
  };
}

// Kept local so the view does not import the whole error component twice.
function errorBanner(error, retry) {
  return h(
    "div",
    { class: "error-banner", role: "alert" },
    h("div", { class: "error-main" }, h("strong", {}, "Could not load overview"), h("span", {}, error.message)),
    h("div", { class: "error-actions" }, h("button", { class: "btn btn-secondary", type: "button", onClick: retry }, "Retry")),
  );
}
