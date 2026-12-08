import * as api from "../api.js";
import { canDo, canMutate, isDefaultNamespace, state } from "../store.js";
import {
  button,
  card,
  confirmDialog,
  emptyState,
  field,
  h,
  jsonBlock,
  loadingBlock,
  mount,
  openDialog,
  sectionHeader,
  table,
  toast,
} from "../ui.js";
import {
  distanceName,
  embeddingPreview,
  formatNumber,
  metadataText,
  shortId,
  truncate,
} from "../format.js";
import {
  normalizeImport,
  parseEmbedding,
  parseEmbeddings,
  parseIdList,
  parseMetadata,
  parsePositiveInt,
  parseWhere,
  parseWhereDocument,
  newId,
  ValidationError,
} from "../validate.js";
import { navigate } from "../router.js";

const PAGE_LIMIT = 50;

export function collectionView(container, id) {
  let disposed = false;
  let collection = null;
  let count = null;
  let shard = null;
  let tab = "records";
  let records = { ids: [], documents: [], metadatas: [], embeddings: null };
  let selected = new Set();
  let recordError = null;
  let recordLoading = false;
  let filterIds = "";
  let filterWhere = "";
  let filterWhereDocument = "";
  let filterLimit = String(PAGE_LIMIT);
  let offset = 0;
  let includeEmbeddings = false;
  let queryState = {
    vectors: "",
    nResults: "10",
    where: "",
    whereDocument: "",
    includeDocuments: true,
    includeMetadatas: true,
    includeDistances: true,
    includeEmbeddings: false,
    results: null,
    error: null,
  };
  let importState = { text: "", mode: "add", error: null, preview: null };

  async function init() {
    try {
      collection = await api.getChromaCollection(state.namespace, id);
      count = await api.count(state.namespace, id).catch(() => null);
      if (isDefaultNamespace()) {
        const native = await api.listNativeCollections().catch(() => null);
        const row = native?.find((item) => item.id === id);
        if (row) {
          shard = row.shard ?? null;
          if (count === null) count = row.count ?? null;
        }
      }
      if (disposed) return;
      render();
      await loadRecords();
    } catch (error) {
      if (!disposed) {
        mount(
          container,
          sectionHeader("Collection"),
          errorBanner(error, () => {
            mount(container, loadingBlock("Loading collection…"));
            init();
          }),
        );
      }
    }
  }

  function dimension() {
    return Number(collection?.dimension) || 0;
  }

  function render() {
    if (!collection) return;
    const tabs = h(
      "div",
      { class: "tabs", role: "tablist", "aria-label": "Collection sections" },
      tabButton("records", "Records"),
      tabButton("query", "Query"),
      tabButton("import", "Import / export"),
    );

    let content;
    if (tab === "records") content = renderRecords();
    else if (tab === "query") content = renderQuery();
    else content = renderImport();

    mount(
      container,
      sectionHeader(
        collection.name,
        `${state.namespace.tenant} / ${state.namespace.database}`,
        h(
          "div",
          { class: "section-actions" },
          h("a", { class: "btn btn-secondary", href: "#/collections" }, "Back"),
          canMutate("collection.delete")
            ? button("Delete collection", {
                variant: "danger-ghost",
                onClick: deleteCollection,
              })
            : null,
        ),
      ),
      h(
        "div",
        { class: "collection-meta" },
        metaItem("Collection id", h("span", { class: "mono", title: collection.id }, shortId(collection.id))),
        metaItem("Dimension", formatNumber(collection.dimension)),
        metaItem("Distance", distanceName(collection.configuration_json)),
        metaItem("Records", count === null ? "unavailable" : formatNumber(count)),
        metaItem("Shard", shard === null || shard === undefined ? "—" : String(shard)),
      ),
      tabs,
      h("div", { class: "tab-content", role: "tabpanel" }, content),
    );
  }

  function tabButton(name, label) {
    return h(
      "button",
      {
        class: `tab ${tab === name ? "tab-active" : ""}`.trim(),
        type: "button",
        role: "tab",
        "aria-selected": tab === name ? "true" : "false",
        onClick: () => {
          tab = name;
          render();
        },
      },
      label,
    );
  }

  function metaItem(label, value) {
    return h("div", { class: "meta-item" }, h("span", { class: "meta-label" }, label), h("span", { class: "meta-value" }, value));
  }

  // -----------------------------------------------------------------------
  // Records
  // -----------------------------------------------------------------------

  function recordRows() {
    return records.ids.map((recordId, index) => ({
      id: recordId,
      index,
      document: records.documents?.[index] ?? null,
      metadata: records.metadatas?.[index] ?? null,
      embedding: records.embeddings?.[index] ?? null,
    }));
  }

  async function loadRecords() {
    recordLoading = true;
    recordError = null;
    render();
    try {
      const ids = parseIdList(filterIds);
      const body = {
        include: ["documents", "metadatas", ...(includeEmbeddings ? ["embeddings"] : [])],
      };
      const where = parseWhere(filterWhere);
      const whereDocument = parseWhereDocument(filterWhereDocument);
      if (ids.length) {
        body.ids = ids;
      } else {
        body.limit = parsePositiveInt(filterLimit, "limit", {
          min: 1,
          max: 1000,
          fallback: PAGE_LIMIT,
        });
        body.offset = offset;
      }
      if (where) body.where = where;
      if (whereDocument) body.where_document = whereDocument;
      const data = await api.getRecords(state.namespace, id, body);
      if (disposed) return;
      records = normalizeRecords(data);
      selected.clear();
    } catch (error) {
      recordError = error;
    } finally {
      recordLoading = false;
      if (!disposed) render();
    }
  }

  function renderRecords() {
    const idsInput = h(
      "textarea",
      {
        class: "input code-input",
        rows: 2,
        placeholder: "Optional: one id per line (or comma-separated)",
        "aria-label": "Record ids",
      },
      filterIds,
    );
    const whereInput = h(
      "textarea",
      {
        class: "input code-input",
        rows: 2,
        placeholder: 'Optional: {"category":{"$eq":"docs"}}',
        "aria-label": "Where filter",
      },
      filterWhere,
    );
    const whereDocumentInput = h(
      "textarea",
      {
        class: "input code-input",
        rows: 2,
        placeholder: 'Optional: {"$contains":"text"}',
        "aria-label": "Where document filter",
      },
      filterWhereDocument,
    );
    const limitInput = h("input", {
      class: "input",
      type: "number",
      min: "1",
      max: "1000",
      value: filterLimit,
      "aria-label": "Page size",
    });
    const embeddingsInput = h("input", { type: "checkbox", checked: includeEmbeddings });

    const apply = async () => {
      filterIds = idsInput.value;
      filterWhere = whereInput.value;
      filterWhereDocument = whereDocumentInput.value;
      filterLimit = limitInput.value;
      includeEmbeddings = embeddingsInput.checked;
      offset = 0;
      await loadRecords();
    };

    const updateButton = canMutate("record.update")
      ? button("Update selected", {
          variant: "secondary",
          disabled: selected.size === 0,
          onClick: openUpdateDialog,
        })
      : null;
    const deleteButton = canMutate("record.delete")
      ? button("Delete selected", {
          variant: "danger-ghost",
          disabled: selected.size === 0,
          onClick: deleteSelected,
        })
      : null;
    const selectedLabel = h(
      "span",
      { class: "muted" },
      selected.size ? `${selected.size} selected` : "none selected",
    );
    const syncActions = () => {
      if (updateButton) updateButton.disabled = selected.size === 0;
      if (deleteButton) deleteButton.disabled = selected.size === 0;
      selectedLabel.textContent = selected.size ? `${selected.size} selected` : "none selected";
      const all = records.ids.length > 0 && records.ids.every((recordId) => selected.has(recordId));
      selectAll.checked = all;
      selectAll.indeterminate = selected.size > 0 && !all;
    };

    const selectAll = h("input", {
      type: "checkbox",
      "aria-label": "Select all records on this page",
      on: {
        change: (event) => {
          if (event.target.checked) records.ids.forEach((recordId) => selected.add(recordId));
          else selected.clear();
          syncActions();
          render();
        },
      },
    });
    selectAll.checked = records.ids.length > 0 && records.ids.every((recordId) => selected.has(recordId));
    selectAll.indeterminate = selected.size > 0 && !selectAll.checked;

    const rows = recordRows();
    const hasFilter = filterWhere.trim() !== "" || filterWhereDocument.trim() !== "";
    const body = recordLoading
      ? loadingBlock("Loading records…")
      : recordError
        ? errorBanner(recordError, loadRecords)
        : rows.length
          ? table({
              caption: "Records on this page",
              columns: [
                {
                  label: selectAll,
                  className: "select-cell",
                  render: (row) =>
                    h("input", {
                      type: "checkbox",
                      checked: selected.has(row.id),
                      "aria-label": `Select record ${row.id}`,
                      on: {
                        change: (event) => {
                          if (event.target.checked) selected.add(row.id);
                          else selected.delete(row.id);
                          syncActions();
                        },
                      },
                    }),
                },
                {
                  label: "ID",
                  className: "mono id-cell",
                  render: (row) => h("span", { title: row.id }, shortId(row.id, 12, 6)),
                },
                {
                  label: "Document",
                  render: (row) =>
                    row.document === null
                      ? h("span", { class: "muted" }, "—")
                      : h("span", { title: row.document }, truncate(row.document, 100)),
                },
                {
                  label: "Metadata",
                  className: "mono metadata-cell",
                  render: (row) =>
                    row.metadata === null
                      ? h("span", { class: "muted" }, "—")
                      : h("span", { title: JSON.stringify(row.metadata, null, 2) }, metadataText(row.metadata)),
                },
                includeEmbeddings
                  ? {
                      label: "Embedding",
                      className: "mono",
                      render: (row) => embeddingPreview(row.embedding),
                    }
                  : null,
                {
                  label: "",
                  className: "actions-cell",
                  render: (row) =>
                    h(
                      "div",
                      { class: "row-actions" },
                      button("View", { variant: "ghost", onClick: () => openRecord(row) }),
                      button("Similar", {
                        variant: "ghost",
                        disabled: !canDo("record.query"),
                        title: row.embedding
                          ? "Query by this record's embedding"
                          : "Fetch this record's embedding and query by it",
                        onClick: () => findSimilar(row),
                      }),
                    ),
                },
              ].filter(Boolean),
              rows,
              empty: "No records returned for this filter.",
            })
          : emptyState(
              "No records",
              "Add a record or change the filter.",
              canMutate("record.add") ? button("Add record", { variant: "primary", onClick: () => openRecordEditor("add") }) : null,
            );

    return h(
      "div",
      { class: "stack" },
      h(
        "div",
        { class: "toolbar" },
        canMutate("record.add")
          ? button("Add record", { variant: "primary", onClick: () => openRecordEditor("add") })
          : null,
        canMutate("record.upsert")
          ? button("Upsert", { variant: "secondary", onClick: () => openRecordEditor("upsert") })
          : null,
        updateButton,
        deleteButton,
        selectedLabel,
        canMutate("record.delete") && hasFilter
          ? button("Delete matching filter", { variant: "danger-ghost", onClick: deleteMatching })
          : null,
        button("Refresh", { variant: "secondary", onClick: loadRecords }),
      ),
      h(
        "div",
        { class: "filter-grid" },
        field({ label: "Ids", control: idsInput, hint: "Ids take precedence over limit/offset." }),
        field({ label: "Where", control: whereInput, hint: "Chroma metadata filter." }),
        field({ label: "Where document", control: whereDocumentInput, hint: "Substring eligibility." }),
        h(
          "div",
          { class: "filter-actions" },
          field({ label: "Page size", control: limitInput }),
          h(
            "label",
            { class: "checkbox-field" },
            embeddingsInput,
            h("span", {}, "Include embeddings"),
          ),
          button("Apply", { variant: "primary", onClick: apply }),
        ),
      ),
      body,
      rows.length
        ? h(
            "div",
            { class: "pagination" },
            h(
              "span",
              { class: "muted" },
              `${idsInput.value.trim() ? "ids mode" : `offset ${offset} · limit ${filterLimit}`}`,
            ),
            h(
              "div",
              { class: "row-actions" },
              button("Prev", {
                variant: "secondary",
                disabled: offset === 0 || Boolean(filterIds.trim()),
                onClick: () => {
                  offset = Math.max(0, offset - Number(filterLimit || PAGE_LIMIT));
                  loadRecords();
                },
              }),
              button("Next", {
                variant: "secondary",
                disabled: rows.length < Number(filterLimit || PAGE_LIMIT) || Boolean(filterIds.trim()),
                onClick: () => {
                  offset += Number(filterLimit || PAGE_LIMIT);
                  loadRecords();
                },
              }),
            ),
          )
        : null,
      h(
        "p",
        { class: "muted small" },
        "Deleting by filter applies to every matching record, not only this page. Chroma evaluates the selection and the delete under one collection lock.",
      ),
    );
  }

  function openRecord(row) {
    const body = h(
      "div",
      { class: "stack" },
      h("div", { class: "mono break" }, row.id),
      h("h3", {}, "Document"),
      h("pre", { class: "pre" }, row.document ?? "—"),
      h("h3", {}, "Metadata"),
      jsonBlock(row.metadata ?? {}, { title: "metadata" }),
      h("h3", {}, "Embedding"),
      h("pre", { class: "pre" }, row.embedding ? JSON.stringify(row.embedding) : "Not loaded"),
    );
    openDialog({
      title: "Record",
      wide: true,
      body,
      actions: [
        {
          label: "Find similar",
          variant: "primary",
          onClick: (modal) => {
            modal.close();
            findSimilar(row);
          },
        },
        { label: "Close", variant: "ghost", onClick: () => true },
      ],
    });
  }

  async function findSimilar(row) {
    try {
      let embedding = row.embedding;
      if (!embedding) {
        const data = await api.getRecords(state.namespace, id, {
          ids: [row.id],
          include: ["embeddings"],
        });
        embedding = data.embeddings?.[0] ?? null;
      }
      if (!embedding) {
        toast("This record has no embedding loaded.", "warning");
        return;
      }
      queryState.vectors = JSON.stringify(embedding);
      tab = "query";
      render();
      await runQuery();
    } catch (error) {
      toast(error.message, "danger", 8000);
    }
  }

  function openRecordEditor(mode) {
    const idInput = h("input", {
      class: "input mono",
      type: "text",
      value: newId(),
      autocomplete: "off",
    });
    const documentInput = h("textarea", { class: "input code-input", rows: 5, placeholder: "Optional document text" });
    const metadataInput = h("textarea", {
      class: "input code-input",
      rows: 4,
      placeholder: 'Optional metadata object: {"category":"docs"}',
    });
    const embeddingInput = h("textarea", {
      class: "input code-input",
      rows: 4,
      placeholder: `Embedding array with ${dimension() || "collection"} dimensions`,
    });
    const dialog = openDialog({
      title: mode === "add" ? "Add record" : "Upsert record",
      wide: true,
      body: h(
        "div",
        { class: "form-grid" },
        field({ label: "ID", control: idInput, hint: "Any non-empty string; a UUID is generated for you." }),
        field({ label: "Document", control: documentInput, hint: "Optional. Stored for filtering and display." }),
        field({ label: "Metadata", control: metadataInput, hint: "Flat JSON values only." }),
        field({
          label: "Embedding",
          control: embeddingInput,
          hint: `Required. Exactly ${dimension() || "the collection's"} dimensions.`,
        }),
      ),
      actions: [
        {
          label: mode === "add" ? "Add" : "Upsert",
          variant: "primary",
          onClick: async (modal) => {
            try {
              const recordId = idInput.value.trim();
              if (!recordId) throw new ValidationError("id is required");
              const embedding = parseEmbedding(embeddingInput.value, dimension());
              const metadata = parseMetadata(metadataInput.value);
              const document = documentInput.value === "" ? null : documentInput.value;
              const body = { ids: [recordId], embeddings: [embedding] };
              if (metadata) body.metadatas = [metadata];
              if (document !== null) body.documents = [document];
              modal.setBusy(true);
              if (mode === "add") await api.addRecords(state.namespace, id, body);
              else await api.upsertRecords(state.namespace, id, body);
              toast(`${mode === "add" ? "Added" : "Upserted"} ${recordId}`, "ok");
              await refreshCount();
              await loadRecords();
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
    idInput.focus();
    idInput.select();
    return dialog;
  }

  function openUpdateDialog() {
    const ids = [...selected];
    if (!ids.length) return;
    const documentInput = h("textarea", {
      class: "input code-input",
      rows: 4,
      placeholder: "Leave blank to keep existing documents",
    });
    const metadataInput = h("textarea", {
      class: "input code-input",
      rows: 4,
      placeholder: "Leave blank to keep existing metadata",
    });
    const embeddingInput = h("textarea", {
      class: "input code-input",
      rows: 4,
      placeholder: "Leave blank to keep existing embeddings",
    });
    openDialog({
      title: `Update ${ids.length} record${ids.length === 1 ? "" : "s"}`,
      wide: true,
      body: h(
        "div",
        { class: "stack" },
        h("p", { class: "muted" }, "The same value is applied to every selected id. Leave a field blank to leave it unchanged."),
        field({ label: "Document", control: documentInput }),
        field({ label: "Metadata", control: metadataInput }),
        field({ label: "Embedding", control: embeddingInput }),
      ),
      actions: [
        {
          label: "Update",
          variant: "primary",
          onClick: async (modal) => {
            try {
              const body = { ids };
              let touched = false;
              if (documentInput.value !== "") {
                body.documents = ids.map(() => documentInput.value);
                touched = true;
              }
              if (metadataInput.value.trim() !== "") {
                const metadata = parseMetadata(metadataInput.value);
                body.metadatas = ids.map(() => metadata);
                touched = true;
              }
              if (embeddingInput.value.trim() !== "") {
                const embedding = parseEmbedding(embeddingInput.value, dimension());
                body.embeddings = ids.map(() => embedding);
                touched = true;
              }
              if (!touched) throw new ValidationError("provide at least one field to update");
              modal.setBusy(true);
              await api.updateRecords(state.namespace, id, body);
              toast(`Updated ${ids.length} record${ids.length === 1 ? "" : "s"}`, "ok");
              selected.clear();
              await loadRecords();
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
  }

  async function deleteSelected() {
    const ids = [...selected];
    if (!ids.length) return;
    const confirmed = await confirmDialog({
      title: `Delete ${ids.length} record${ids.length === 1 ? "" : "s"}?`,
      message: "The selected records are removed through the replicated log.",
      confirmLabel: "Delete records",
      danger: true,
    });
    if (!confirmed) return;
    try {
      const result = await api.deleteRecords(state.namespace, id, { ids });
      toast(`Deleted ${result?.deleted ?? ids.length} record(s)`, "ok");
      selected.clear();
      await refreshCount();
      await loadRecords();
    } catch (error) {
      toast(error.message, "danger", 8000);
    }
  }

  async function deleteMatching() {
    let where;
    let whereDocument;
    try {
      where = parseWhere(filterWhere);
      whereDocument = parseWhereDocument(filterWhereDocument);
      if (!where && !whereDocument) throw new ValidationError("provide a where or where_document filter");
    } catch (error) {
      toast(error.message, "danger", 8000);
      return;
    }
    const confirmed = await confirmDialog({
      title: "Delete all matching records?",
      message:
        "This applies to every record matching the filter, not only the current page. The selection and delete run under one collection lock.",
      confirmLabel: "Delete matching",
      danger: true,
    });
    if (!confirmed) return;
    try {
      const body = {};
      if (where) body.where = where;
      if (whereDocument) body.where_document = whereDocument;
      const result = await api.deleteRecords(state.namespace, id, body);
      toast(`Deleted ${result?.deleted ?? 0} matching record(s)`, "ok");
      selected.clear();
      await refreshCount();
      await loadRecords();
    } catch (error) {
      toast(error.message, "danger", 8000);
    }
  }

  async function refreshCount() {
    count = await api.count(state.namespace, id).catch(() => count);
  }

  // -----------------------------------------------------------------------
  // Query
  // -----------------------------------------------------------------------

  async function runQuery() {
    const vectorsInput = container.querySelector("#query-vectors");
    const nResultsInput = container.querySelector("#query-n");
    const whereInput = container.querySelector("#query-where");
    const whereDocumentInput = container.querySelector("#query-where-document");
    if (!vectorsInput || !nResultsInput) return;
    try {
      queryState.vectors = vectorsInput.value;
      queryState.nResults = nResultsInput.value;
      queryState.where = whereInput?.value ?? "";
      queryState.whereDocument = whereDocumentInput?.value ?? "";
      const queryEmbeddings = parseEmbeddings(queryState.vectors, dimension());
      const nResults = parsePositiveInt(queryState.nResults, "n_results", { min: 1, max: 10_000 });
      const body = { query_embeddings: queryEmbeddings, n_results: nResults, include: [] };
      if (queryState.includeDocuments) body.include.push("documents");
      if (queryState.includeMetadatas) body.include.push("metadatas");
      if (queryState.includeDistances) body.include.push("distances");
      if (queryState.includeEmbeddings) body.include.push("embeddings");
      const where = parseWhere(queryState.where);
      const whereDocument = parseWhereDocument(queryState.whereDocument);
      if (where) body.where = where;
      if (whereDocument) body.where_document = whereDocument;
      queryState.error = null;
      queryState.results = null;
      render();
      const result = await api.queryRecords(state.namespace, id, body);
      queryState.results = result;
      render();
    } catch (error) {
      queryState.error = error;
      render();
    }
  }

  function renderQuery() {
    const results = queryState.results;
    const include = new Set(results?.include ?? []);
    const queryVectors = h(
      "textarea",
      {
        id: "query-vectors",
        class: "input code-input",
        rows: 6,
        placeholder: `One vector: [0.1, 0.2, ...]\nSeveral: [[...], [...]]`,
      },
      queryState.vectors,
    );
    const nResults = h("input", {
      id: "query-n",
      class: "input",
      type: "number",
      min: "1",
      max: "10000",
      value: queryState.nResults,
    });
    const where = h(
      "textarea",
      {
        id: "query-where",
        class: "input code-input",
        rows: 2,
        placeholder: 'Optional: {"year":{"$gte":2020}}',
      },
      queryState.where,
    );
    const whereDocument = h(
      "textarea",
      {
        id: "query-where-document",
        class: "input code-input",
        rows: 2,
        placeholder: 'Optional: {"$contains":"vector"}',
      },
      queryState.whereDocument,
    );

    const check = (label, key, hint = null) => {
      const input = h("input", {
        type: "checkbox",
        checked: queryState[key],
        on: {
          change: (event) => {
            queryState[key] = event.target.checked;
          },
        },
      });
      return h("label", { class: "checkbox-field" }, input, h("span", {}, label), hint ? h("span", { class: "field-hint" }, hint) : null);
    };

    const resultsNode = !results
      ? emptyState("No query yet", "Provide an embedding and run a query. The server does not embed text.")
      : (results.ids ?? []).length === 0
        ? emptyState("No matches", "The query returned no records.")
        : h(
            "div",
            { class: "stack" },
            ...(results.ids ?? []).map((ids, queryIndex) =>
              card(
                `Query ${queryIndex + 1}`,
                table({
                  caption: `Results for query ${queryIndex + 1}`,
                  columns: [
                    {
                      label: "Rank",
                      className: "num",
                      render: (row) => row.rank,
                    },
                    {
                      label: "ID",
                      className: "mono id-cell",
                      render: (row) => h("span", { title: row.id }, shortId(row.id, 12, 6)),
                    },
                    include.has("distances")
                      ? {
                          label: "Distance",
                          className: "num",
                          render: (row) => (row.distance === null || row.distance === undefined ? "—" : Number(row.distance).toFixed(6)),
                        }
                      : null,
                    include.has("documents")
                      ? {
                          label: "Document",
                          render: (row) =>
                            row.document === null
                              ? h("span", { class: "muted" }, "—")
                              : h("span", { title: row.document }, truncate(row.document, 100)),
                        }
                      : null,
                    include.has("metadatas")
                      ? {
                          label: "Metadata",
                          className: "mono",
                          render: (row) =>
                            row.metadata === null
                              ? h("span", { class: "muted" }, "—")
                              : h("span", { title: JSON.stringify(row.metadata, null, 2) }, metadataText(row.metadata)),
                        }
                      : null,
                    include.has("embeddings")
                      ? {
                          label: "Embedding",
                          className: "mono",
                          render: (row) => embeddingPreview(row.embedding),
                        }
                      : null,
                  ].filter(Boolean),
                  rows: ids.map((recordId, rank) => ({
                    rank: rank + 1,
                    id: recordId,
                    distance: results.distances?.[queryIndex]?.[rank] ?? null,
                    document: results.documents?.[queryIndex]?.[rank] ?? null,
                    metadata: results.metadatas?.[queryIndex]?.[rank] ?? null,
                    embedding: results.embeddings?.[queryIndex]?.[rank] ?? null,
                  })),
                }),
              ),
            ),
          );

    return h(
      "div",
      { class: "stack" },
      card(
        "Vector query",
        h(
          "div",
          { class: "stack" },
          field({
            label: "Query embeddings",
            control: queryVectors,
            hint: "One vector, or an array of vectors. Text is not embedded by the server.",
          }),
          h(
            "div",
            { class: "query-grid" },
            field({ label: "n_results", control: nResults }),
            field({ label: "Where", control: where }),
            field({ label: "Where document", control: whereDocument }),
          ),
          h(
            "div",
            { class: "checkbox-row" },
            check("Documents", "includeDocuments"),
            check("Metadata", "includeMetadatas"),
            check("Distances", "includeDistances"),
            check("Embeddings", "includeEmbeddings", "Can be large."),
          ),
          h(
            "div",
            { class: "row-actions" },
            button("Run query", {
              variant: "primary",
              disabled: !canDo("record.query"),
              onClick: runQuery,
            }),
            button("Use selected record's embedding", {
              variant: "secondary",
              disabled: selected.size !== 1 || !canDo("record.query"),
              onClick: () => {
                const recordId = [...selected][0];
                const row = recordRows().find((item) => item.id === recordId);
                if (row) findSimilar(row);
              },
            }),
            h("span", { class: "muted" }, selected.size === 1 ? "1 selected" : "select one record to use its embedding"),
          ),
          queryState.error ? errorBanner(queryState.error, runQuery) : null,
        ),
      ),
      resultsNode,
    );
  }

  // -----------------------------------------------------------------------
  // Import / export
  // -----------------------------------------------------------------------

  async function importRecords() {
    const textarea = container.querySelector("#import-text");
    const mode = container.querySelector("#import-mode");
    if (!textarea || !mode) return;
    importState.text = textarea.value;
    importState.mode = mode.value;
    try {
      const parsed = JSON.parse(importState.text);
      const payload = normalizeImport(parsed, dimension());
      importState.preview = payload;
      importState.error = null;
      render();
    } catch (error) {
      importState.error = error;
      importState.preview = null;
      render();
    }
  }

  async function commitImport() {
    const textarea = container.querySelector("#import-text");
    const mode = container.querySelector("#import-mode");
    if (!textarea || !mode) return;
    importState.text = textarea.value;
    importState.mode = mode.value;
    let payload;
    try {
      payload = normalizeImport(JSON.parse(importState.text), dimension());
      importState.preview = payload;
      importState.error = null;
    } catch (error) {
      importState.error = error;
      importState.preview = null;
      render();
      return;
    }
    const body = { ids: payload.ids, embeddings: payload.embeddings };
    if (payload.metadatas.some((item) => item !== null)) body.metadatas = payload.metadatas;
    if (payload.documents.some((item) => item !== null)) body.documents = payload.documents;
    try {
      if (importState.mode === "upsert") await api.upsertRecords(state.namespace, id, body);
      else await api.addRecords(state.namespace, id, body);
      toast(
        `${importState.mode === "upsert" ? "Upserted" : "Added"} ${payload.ids.length} records${
          payload.generated ? ` (${payload.generated} ids generated)` : ""
        }`,
        "ok",
      );
      importState.text = "";
      importState.preview = null;
      tab = "records";
      offset = 0;
      await refreshCount();
      await loadRecords();
    } catch (error) {
      importState.error = error;
      render();
    }
  }

  function renderImport() {
    const textarea = h(
      "textarea",
      {
        id: "import-text",
        class: "input code-input import-text",
        rows: 14,
        placeholder:
          '[{"id":"a","embedding":[0.1,0.2],"metadata":{"k":"v"},"document":"text"}]\n\nor\n\n{"ids":["a"],"embeddings":[[0.1,0.2]],"metadatas":[{"k":"v"}],"documents":["text"]}',
      },
      importState.text,
    );
    const mode = h(
      "select",
      { id: "import-mode", class: "input" },
      h("option", { value: "add", selected: importState.mode === "add" }, "Add (fails on duplicate id)"),
      h("option", { value: "upsert", selected: importState.mode === "upsert" }, "Upsert (replace existing)"),
    );
    const file = h("input", {
      type: "file",
      accept: ".json,application/json",
      class: "input",
      on: {
        change: async (event) => {
          const selectedFile = event.target.files?.[0];
          if (!selectedFile) return;
          if (selectedFile.size > 16 * 1024 * 1024) {
            importState.error = new ValidationError("import file exceeds 16 MiB");
            render();
            return;
          }
          try {
            importState.text = await selectedFile.text();
            importState.preview = null;
            importState.error = null;
          } catch (error) {
            importState.error = error;
          }
          render();
        },
      },
    });

    const preview = importState.preview;
    return h(
      "div",
      { class: "stack" },
      card(
        "Bulk import",
        h(
          "div",
          { class: "stack" },
          h(
            "p",
            { class: "muted" },
            "Accepts the native parallel-array shape or an array of records. Missing ids are generated. Embeddings are required and must match the collection dimension.",
          ),
          field({ label: "File", control: file }),
          field({ label: "JSON", control: textarea }),
          h(
            "div",
            { class: "row-actions" },
            field({ label: "Mode", control: mode }),
            button("Preview", { variant: "secondary", onClick: importRecords }),
            button("Import", { variant: "primary", onClick: commitImport }),
          ),
          importState.error ? errorBanner(importState.error, importRecords) : null,
          preview
            ? h(
                "div",
                { class: "callout callout-info" },
                h("strong", {}, `${preview.ids.length} record(s) ready`),
                h(
                  "p",
                  {},
                  `${preview.generated} generated id(s) · ${preview.embeddings[0]?.length ?? 0} dimensions`,
                ),
              )
            : null,
        ),
      ),
      card(
        "Export current page",
        h(
          "div",
          { class: "stack" },
          h("p", { class: "muted" }, "Downloads the records currently shown, in the native parallel-array shape."),
          h(
            "div",
            { class: "row-actions" },
            button("Download page JSON", {
              variant: "secondary",
              onClick: () => {
                const payload = {
                  ids: records.ids,
                  metadatas: records.metadatas ?? records.ids.map(() => null),
                  documents: records.documents ?? records.ids.map(() => null),
                };
                if (records.embeddings) payload.embeddings = records.embeddings;
                const text = JSON.stringify(payload, null, 2);
                const blob = new Blob([text], { type: "application/json" });
                const url = URL.createObjectURL(blob);
                const anchor = h("a", { href: url, download: `${collection.name}-page.json` });
                document.body.append(anchor);
                anchor.click();
                anchor.remove();
                URL.revokeObjectURL(url);
              },
            }),
            h(
              "span",
              { class: "muted" },
              records.embeddings ? "embeddings included" : "enable embeddings in Records to include them",
            ),
          ),
        ),
      ),
    );
  }

  async function deleteCollection() {
    const confirmed = await confirmDialog({
      title: `Delete ${collection.name}?`,
      message: "This deletes the collection and all of its records. The id is tombstoned, so a log replay cannot resurrect it.",
      confirmLabel: "Delete collection",
      danger: true,
      requireText: collection.name,
    });
    if (!confirmed) return;
    try {
      await api.deleteCollection(state.namespace, collection.id);
      toast(`Deleted ${collection.name}`, "ok");
      navigate("/collections");
    } catch (error) {
      toast(error.message, "danger", 8000);
    }
  }

  init();

  return {
    destroy() {
      disposed = true;
    },
  };
}

function normalizeRecords(data) {
  const ids = data.ids ?? [];
  const documents = data.documents ?? ids.map(() => null);
  const metadatas = data.metadatas ?? ids.map(() => null);
  return {
    ids,
    documents,
    metadatas,
    embeddings: data.embeddings ?? null,
  };
}

function errorBanner(error, retry) {
  return h(
    "div",
    { class: "error-banner", role: "alert" },
    h("div", { class: "error-main" }, h("strong", {}, "Request failed"), h("span", {}, error.message)),
    h(
      "div",
      { class: "error-actions" },
      h("button", { class: "btn btn-secondary", type: "button", onClick: retry }, "Retry"),
    ),
  );
}
