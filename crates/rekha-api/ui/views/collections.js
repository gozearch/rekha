import * as api from "../api.js";
import { canDo, canMutate, isDefaultNamespace, state } from "../store.js";
import {
  button,
  card,
  confirmDialog,
  emptyState,
  field,
  h,
  mount,
  openDialog,
  sectionHeader,
  table,
  toast,
} from "../ui.js";
import { distanceName, formatNumber, shortId } from "../format.js";
import { parsePositiveInt, ValidationError } from "../validate.js";

export function collectionsView(container) {
  let timer = null;
  let disposed = false;
  let rows = [];
  let search = "";
  let lastUpdated = null;
  let loadError = null;

  async function load() {
    if (disposed) return;
    if (document.querySelector("dialog[open]")) return;
    try {
      const collections = await loadCollections();
      if (disposed) return;
      rows = collections;
      lastUpdated = new Date();
      loadError = null;
      render();
    } catch (error) {
      if (!disposed) {
        loadError = error;
        render();
      }
    }
  }

  function render() {
    const term = search.trim().toLowerCase();
    const visible = term
      ? rows.filter(
          (row) =>
            row.name.toLowerCase().includes(term) || String(row.id).toLowerCase().includes(term),
        )
      : rows;

    const canCreate = canMutate("collection.create");
    const canDelete = canMutate("collection.delete");

    const content = visible.length
      ? table({
          caption: "Collections in this namespace",
          columns: [
            {
              label: "Name",
              render: (row) =>
                h(
                  "a",
                  { class: "text-link collection-name", href: `#/collections/${encodeURIComponent(row.id)}` },
                  row.name,
                ),
            },
            {
              label: "ID",
              className: "mono",
              render: (row) => h("span", { title: row.id }, shortId(row.id)),
            },
            {
              label: "Dimension",
              className: "num",
              render: (row) => formatNumber(row.dimension),
            },
            {
              label: "Distance",
              render: (row) => distanceName(row.distance),
            },
            {
              label: "Records",
              className: "num",
              render: (row) =>
                row.count === null || row.count === undefined
                  ? h("span", { class: "muted", title: "No replica answered the count" }, "unavailable")
                  : formatNumber(row.count),
            },
            {
              label: "Shard",
              className: "num",
              render: (row) =>
                row.shard === null || row.shard === undefined
                  ? h("span", { class: "muted" }, "—")
                  : h("span", { class: "mono" }, String(row.shard)),
            },
            {
              label: "",
              className: "actions-cell",
              render: (row) =>
                h(
                  "div",
                  { class: "row-actions" },
                  h(
                    "a",
                    { class: "btn btn-ghost btn-small", href: `#/collections/${encodeURIComponent(row.id)}` },
                    "Open",
                  ),
                  canDelete
                    ? button("Delete", {
                        variant: "danger-ghost",
                        onClick: () => removeCollection(row),
                      })
                    : null,
                ),
            },
          ],
          rows: visible,
          empty: term ? "No collection matches this search." : "No collections yet.",
        })
      : emptyState(
          term ? "No matching collections" : "No collections yet",
          term
            ? "Try a different name or id."
            : "Create a collection to start adding records.",
          canCreate && !term ? button("Create collection", { variant: "primary", onClick: createCollection }) : null,
        );

    mount(
      container,
      sectionHeader(
        "Collections",
        `Namespace ${state.namespace?.tenant ?? "—"} / ${state.namespace?.database ?? "—"}`,
        h(
          "div",
          { class: "section-actions" },
          h(
            "input",
            {
              class: "input search-input",
              type: "search",
              placeholder: "Search name or id",
              value: search,
              "aria-label": "Search collections",
              on: {
                input: (event) => {
                  search = event.target.value;
                  render();
                  const input = container.querySelector(".search-input");
                  input?.focus();
                  input?.setSelectionRange(search.length, search.length);
                },
              },
            },
          ),
          canCreate ? button("Create collection", { variant: "primary", onClick: createCollection }) : null,
          button("Refresh", {
            variant: "secondary",
            onClick: load,
          }),
        ),
      ),
      !canDo("collection.list")
        ? card(
            "Collection list requires collection.list",
            h("p", {}, "This API key can use the UI, but not list collections in this namespace."),
          )
        : loadError
          ? errorBanner(loadError, load)
          : content,
      h(
        "div",
        { class: "table-footer" },
        h("span", { class: "muted" }, `${visible.length} of ${rows.length} collections`),
        h(
          "span",
          { class: "muted" },
          lastUpdated ? `updated ${lastUpdated.toLocaleTimeString()}` : "",
        ),
      ),
    );
  }

  async function createCollection() {
    const name = h("input", { class: "input", type: "text", autocomplete: "off", placeholder: "documents" });
    const dimension = h("input", {
      class: "input",
      type: "number",
      min: "1",
      max: "65536",
      step: "1",
      placeholder: "e.g. 1536",
    });
    const distance = h(
      "select",
      { class: "input" },
      h("option", { value: "l2" }, "L2 (squared Euclidean)"),
      h("option", { value: "cosine" }, "Cosine"),
      h("option", { value: "ip" }, "Inner product"),
    );
    const partitioned = h("input", { type: "checkbox" });

    const dialog = openDialog({
      title: "Create collection",
      wide: true,
      body: h(
        "div",
        { class: "form-grid" },
        field({
          label: "Name",
          control: name,
          hint: "Unique within this tenant and database.",
        }),
        field({
          label: "Dimension",
          control: dimension,
          hint: "Every embedding in this collection must have exactly this length.",
        }),
        field({
          label: "Distance",
          control: distance,
          hint: "L2 is squared Euclidean; cosine normalizes vectors; inner product is raw.",
        }),
        h(
          "label",
          { class: "checkbox-field" },
          partitioned,
          h("span", {}, "Partition across shards"),
          h("span", { class: "field-hint" }, "Advanced: places records by id across shard groups."),
        ),
      ),
      actions: [
        {
          label: "Create",
          variant: "primary",
          onClick: async (modal) => {
            try {
              const parsedDimension = parsePositiveInt(dimension.value, "dimension", {
                min: 1,
                max: 65_536,
              });
              if (!name.value.trim()) throw new ValidationError("name is required");
              modal.setBusy(true);
              const created = await api.createCollection(state.namespace, {
                name: name.value.trim(),
                dimension: parsedDimension,
                distance: distance.value,
                partitioned: partitioned.checked,
              });
              toast(`Created ${created.name}`, "ok");
              // The detail view refetches the collection; do not turn a
              // successful create into a failure if the list refresh races a
              // read from a lagging follower.
              window.location.hash = `#/collections/${encodeURIComponent(created.id)}`;
              return true;
            } catch (error) {
              modal.setError(error.message);
              return false;
            } finally {
              modal.setBusy(false);
            }
          },
        },
        { label: "Cancel", variant: "ghost", onClick: () => true },
      ],
    });
    name.focus();
    return dialog;
  }

  async function removeCollection(row) {
    const confirmed = await confirmDialog({
      title: `Delete ${row.name}?`,
      message:
        "This removes the collection and all of its records. The id is tombstoned, so a log replay cannot resurrect it.",
      confirmLabel: "Delete collection",
      danger: true,
      requireText: row.name,
    });
    if (!confirmed) return;
    try {
      await api.deleteCollection(state.namespace, row.id);
      toast(`Deleted ${row.name}`, "ok");
      rows = rows.filter((item) => item.id !== row.id);
      render();
    } catch (error) {
      toast(error.message, "danger", 8000);
    }
  }

  load();
  timer = window.setInterval(() => {
    if (!document.hidden && !document.activeElement?.matches("input, textarea, select")) load();
  }, 10_000);

  return {
    destroy() {
      disposed = true;
      if (timer) window.clearInterval(timer);
    },
  };
}

async function loadCollections() {
  if (isDefaultNamespace()) {
    const native = await api.listNativeCollections();
    return native.map((row) => ({
      id: row.id,
      name: row.name,
      dimension: row.dimension,
      distance: row.distance,
      count: row.count,
      shard: row.shard ?? null,
      native: true,
    }));
  }
  const chroma = await api.listChromaCollections(state.namespace);
  const counts = await mapLimit(chroma, 4, (row) =>
    api.count(state.namespace, row.id).catch(() => null),
  );
  return chroma.map((row, index) => ({
    id: row.id,
    name: row.name,
    dimension: row.dimension,
    distance: row.configuration_json ?? row.metadata ?? null,
    count: counts[index],
    shard: null,
    native: false,
  }));
}

async function mapLimit(items, limit, fn) {
  const results = new Array(items.length);
  let cursor = 0;
  const workers = Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (cursor < items.length) {
      const index = cursor;
      cursor += 1;
      results[index] = await fn(items[index], index);
    }
  });
  await Promise.all(workers);
  return results;
}

function errorBanner(error, retry) {
  return h(
    "div",
    { class: "error-banner", role: "alert" },
    h("div", { class: "error-main" }, h("strong", {}, "Could not load collections"), h("span", {}, error.message)),
    h("div", { class: "error-actions" }, h("button", { class: "btn btn-secondary", type: "button", onClick: retry }, "Retry")),
  );
}
