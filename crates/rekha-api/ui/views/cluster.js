import * as api from "../api.js";
import { canDo, state } from "../store.js";
import {
  badge,
  card,
  emptyState,
  h,
  kv,
  mount,
  sectionHeader,
  stat,
  statusBadge,
  table,
} from "../ui.js";
import { formatDate, formatDuration, formatNumber, roleLabel } from "../format.js";
import { permissionText } from "../authz.js";

export function clusterView(container) {
  let timer = null;
  let disposed = false;

  async function load() {
    if (disposed) return;
    let ready;
    try {
      ready = await api.ready();
    } catch (error) {
      if (!disposed) {
        mount(container, sectionHeader("Cluster"), errorBanner(error, load));
      }
      return;
    }
    if (disposed) return;

    if (!canDo("cluster.read")) {
      render(ready, null, null, null);
      return;
    }

    let membership = null;
    let placement = null;
    let membershipError = null;
    try {
      membership = await api.membership();
    } catch (error) {
      membershipError = error;
    }
    try {
      placement = await api.placement();
    } catch (error) {
      if (!membershipError && error.status !== 404) membershipError = error;
    }
    if (disposed) return;
    render(ready, membership, placement, membershipError);
  }

  function render(ready, membership, placement, membershipError) {
    const body = ready.body ?? {};
    const cluster = body.cluster ?? null;
    const voters = membership?.voters ?? [];
    const learners = membership?.learners ?? [];
    const details = new Map((membership?.voters_detail ?? []).map((entry) => [entry.node, entry]));
    const learnersByNode = new Map(learners.map((entry) => [entry.node, entry]));
    const quorum = voters.length ? Math.floor(voters.length / 2) + 1 : null;

    const warnings = [];
    if (body.ready === false) {
      warnings.push(
        h(
          "div",
          { class: "callout callout-danger" },
          h("strong", {}, "This node is not ready"),
          h("p", {}, body.error ?? "The node reports that it cannot serve writes."),
          body.apply_failure
            ? h("p", {}, `apply failure: ${body.apply_failure.error ?? "see diagnostics"}`)
            : null,
        ),
      );
    }
    if (cluster && cluster.leader === null) {
      warnings.push(
        h(
          "div",
          { class: "callout callout-warning" },
          h("strong", {}, "No leader"),
          h("p", {}, "The metadata group is mid-election. Writes are refused until a leader is elected."),
        ),
      );
    }
    if (body.shards?.without_leader?.length) {
      warnings.push(
        h(
          "div",
          { class: "callout callout-warning" },
          h("strong", {}, "Shards without a leader"),
          h("p", {}, `Shard(s) ${body.shards.without_leader.join(", ")} have no leader on this node.`),
        ),
      );
    }

    if (!canDo("cluster.read")) {
      mount(
        container,
        sectionHeader("Cluster", "Configured membership and per-shard leadership."),
        card(
          "Cluster detail requires cluster.read",
          h(
            "div",
            { class: "stack" },
            h("p", {}, "This API key can read its own node's readiness, but not the cluster membership."),
            state.me?.permissions?.length
              ? h(
                  "div",
                  { class: "permission-list" },
                  h("div", { class: "muted" }, "This key has:"),
                  ...state.me.permissions.map((permission) =>
                    h("code", { class: "permission" }, permissionText(permission)),
                  ),
                )
              : h("p", { class: "muted" }, "No permissions were reported for this key."),
            h(
              "p",
              { class: "muted" },
              "Ask an administrator for cluster.read, or use an operator key.",
            ),
          ),
        ),
        localNodeCard(ready),
      );
      return;
    }

    if (membershipError) {
      mount(
        container,
        sectionHeader("Cluster"),
        errorBanner(membershipError, load),
        localNodeCard(ready),
      );
      return;
    }

    const voterRows = voters.map((node) => {
      const detail = details.get(node);
      const isLeader = membership.leader === node;
      const isLocal = cluster?.node_id === node;
      return {
        node,
        role: "Voter",
        leader: isLeader,
        local: isLocal,
        matched: detail?.matched_index ?? null,
        lag: detail?.lag ?? null,
        known: Boolean(detail),
      };
    });
    const learnerRows = learners.map((learner) => ({
      node: learner.node,
      role: "Learner",
      leader: false,
      local: cluster?.node_id === learner.node,
      matched: learner.matched_index ?? null,
      lag: learner.lag ?? null,
      known: true,
      learner: true,
    }));
    const allRows = [...voterRows, ...learnerRows];

    const membershipTable = table({
      caption: "Configured voters and learners",
      columns: [
        {
          label: "Node",
          render: (row) => h("span", { class: "mono" }, String(row.node)),
        },
        {
          label: "Role",
          render: (row) => badge(row.learner ? "muted" : "info", row.role),
        },
        {
          label: "Leader",
          render: (row) => (row.leader ? badge("ok", "leader") : h("span", { class: "muted" }, "—")),
        },
        {
          label: "Local",
          render: (row) => (row.local ? badge("info", "this node") : h("span", { class: "muted" }, "—")),
        },
        {
          label: "Matched index",
          render: (row) =>
            row.known && row.matched !== null && row.matched !== undefined
              ? formatNumber(row.matched)
              : h("span", { class: "muted" }, "unknown"),
        },
        {
          label: "Lag",
          render: (row) =>
            row.known && row.lag !== null && row.lag !== undefined
              ? formatNumber(row.lag)
              : h("span", { class: "muted" }, "unknown"),
        },
      ],
      rows: allRows,
      empty: "No membership was reported.",
    });

    const replicationNote =
      membership.replication_known === true
        ? "Replication positions come from the leader's view. Null means unknown, not caught up."
        : membership.replication_known === false
          ? "This node is not the leader, so per-voter replication positions are not known here. Open the leader's UI for that view."
          : "This node did not report whether per-voter replication positions are known.";

    const shardRows = (membership.shards ?? []).map((shard) => ({
      shard: shard.shard,
      leader: shard.leader,
    }));

    mount(
      container,
      sectionHeader(
        "Cluster",
        "Configured membership, the current leader, and shard leadership.",
        h(
          "div",
          { class: "section-actions" },
          h("span", { class: "last-updated" }, `updated ${new Date().toLocaleTimeString()}`),
          h("button", { class: "btn btn-secondary", type: "button", onClick: load }, "Refresh"),
        ),
      ),
      ...warnings,
      h(
        "div",
        { class: "stats-grid" },
        stat("Leader", membership.leader ?? "none", {
          hint: `term ${formatNumber(membership.term ?? cluster?.term)}`,
          kind: membership.leader === null ? "danger" : "ok",
        }),
        stat("Configured voters", formatNumber(voters.length), {
          hint: quorum ? `quorum ${quorum} of ${voters.length}` : "no voters",
        }),
        stat("Learners", formatNumber(learners.length), { hint: "non-voting replicas" }),
        stat("Hosted shards", formatNumber(body.shards?.hosted ?? 0), {
          hint: `${body.shards?.without_leader?.length ?? 0} without a leader`,
        }),
      ),
      h(
        "div",
        { class: "callout callout-info" },
        h("strong", {}, "Configured voters are not a liveness list"),
        h(
          "p",
          {},
          "Stopping a node does not remove it from the Raft configuration. With three voters, a quorum is two, so one stopped node does not stop the cluster. Removing a voter requires a rebalance; the remove_member endpoint is refused while shards are placed.",
        ),
      ),
      card(
        "Membership",
        h(
          "div",
          { class: "stack" },
          h("p", { class: "muted" }, replicationNote),
          membershipTable,
          membership.voters_detail?.length
            ? h(
                "p",
                { class: "muted small" },
                "Matched index is the highest log entry the leader has replicated to that node. Lag is last_log_index minus matched. A node can have a stale matched index while idle; this is not a heartbeat.",
              )
            : null,
        ),
        {
          actions: h("span", { class: "badge badge-muted" }, `${voters.length} configured`),
        },
      ),
      h(
        "div",
        { class: "two-col" },
        card(
          "Local node",
          cluster
            ? kv([
                ["Node", cluster.node_id],
                ["Role", roleLabel(cluster.role)],
                ["Term", formatNumber(cluster.term)],
                ["Applied index", formatNumber(cluster.applied_index)],
                [
                  "Quorum age",
                  cluster.quorum_age_ms === null || cluster.quorum_age_ms === undefined
                    ? "not reported"
                    : formatDuration(cluster.quorum_age_ms),
                ],
                ["Readiness", statusBadge(body.ready === true, body.ready === true ? "ready" : "not ready")],
              ])
            : emptyState("Single-node mode", "No Raft group is configured."),
        ),
        card(
          "Placement",
          placement
            ? kv([
                ["Shard count", formatNumber(placement.shard_count)],
                ["Replication factor", formatNumber(placement.replication_factor)],
                ["Voters", (placement.voters ?? []).join(", ") || "—"],
              ])
            : emptyState("Placement unavailable", "This node did not return placement information."),
        ),
      ),
      card(
        "Shard leaders hosted by this node",
        shardRows.length
          ? table({
              caption: "Shards hosted by this node and their leaders",
              columns: [
                { label: "Shard", render: (row) => h("span", { class: "mono" }, String(row.shard)) },
                {
                  label: "Leader",
                  render: (row) =>
                    row.leader === null || row.leader === undefined
                      ? badge("danger", "no leader")
                      : h("span", { class: "mono" }, String(row.leader)),
                },
              ],
              rows: shardRows,
            })
          : emptyState(
              "No hosted shards",
              "This node is not hosting any shard groups, or the membership response did not include them.",
            ),
      ),
      membership.last_promotion
        ? card(
            "Last promotion",
            kv([
              ["Group", membership.last_promotion.group ?? "—"],
              ["Node", membership.last_promotion.node ?? "—"],
              ["Outcome", membership.last_promotion.outcome ?? "—"],
              ["Lag", membership.last_promotion.lag ?? "—"],
              ["At", formatDate(membership.last_promotion.at_ms)],
            ]),
          )
        : null,
    );
  }

  function localNodeCard(ready) {
    const body = ready.body ?? {};
    const cluster = body.cluster ?? null;
    return card(
      "Local node",
      cluster
        ? kv([
            ["Node", cluster.node_id],
            ["Role", roleLabel(cluster.role)],
            ["Leader", cluster.leader ?? "none"],
            ["Term", formatNumber(cluster.term)],
            ["Applied index", formatNumber(cluster.applied_index)],
            ["Readiness", statusBadge(body.ready === true, body.ready === true ? "ready" : "not ready")],
          ])
        : emptyState("Single-node mode", "No Raft group is configured."),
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

function errorBanner(error, retry) {
  return h(
    "div",
    { class: "error-banner", role: "alert" },
    h("div", { class: "error-main" }, h("strong", {}, "Could not load cluster"), h("span", {}, error.message)),
    h("div", { class: "error-actions" }, h("button", { class: "btn btn-secondary", type: "button", onClick: retry }, "Retry")),
  );
}
