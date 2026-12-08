// Small DOM toolkit. There is no template string interpolation of server data:
// children that are strings become text nodes, so a collection name or document
// containing markup is displayed, never parsed.

let idCounter = 0;

export function nextId(prefix = "ui") {
  idCounter += 1;
  return `${prefix}-${idCounter}`;
}

export function h(tag, attrs = null, ...children) {
  const element = document.createElement(tag);
  if (attrs) {
    for (const [name, value] of Object.entries(attrs)) {
      if (value === null || value === undefined || value === false) continue;
      if (name === "class" || name === "className") element.className = value;
      else if (name === "text") element.textContent = String(value);
      else if (name === "dataset") Object.assign(element.dataset, value);
      else if (name === "on") {
        for (const [event, handler] of Object.entries(value)) {
          element.addEventListener(event, handler);
        }
      } else if (/^on[A-Z]/.test(name) && typeof value === "function") {
        // `h("button", { onClick })` is a common shortcut. Setting it as an
        // attribute would create an inline handler, which the CSP forbids.
        element.addEventListener(name.slice(2).toLowerCase(), value);
      } else if (name === "value" || name === "checked" || name === "disabled" || name === "selected") {
        element[name] = value;
      } else if (value === true) {
        element.setAttribute(name, "");
      } else {
        element.setAttribute(name, String(value));
      }
    }
  }
  append(element, ...children);
  return element;
}

export function append(parent, ...children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    parent.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return parent;
}

export function clear(element) {
  element.replaceChildren();
  return element;
}

export function mount(container, ...children) {
  clear(container);
  append(container, ...children);
  return container;
}

export function button(label, { variant = "secondary", onClick, disabled = false, type = "button", title } = {}) {
  return h(
    "button",
    {
      class: `btn btn-${variant}`,
      type,
      disabled,
      title: title ?? null,
      on: onClick ? { click: onClick } : undefined,
    },
    label,
  );
}

export function link(label, href, { class: className = "" } = {}) {
  return h("a", { class: className, href }, label);
}

export function badge(kind, label) {
  return h("span", { class: `badge badge-${kind}` }, label);
}

export function statusBadge(ok, label) {
  return badge(ok ? "ok" : "danger", label);
}

export function card(title, body, { actions = null, class: className = "" } = {}) {
  return h(
    "section",
    { class: `card ${className}`.trim() },
    h(
      "div",
      { class: "card-head" },
      h("h2", { class: "card-title" }, title),
      actions ? h("div", { class: "card-actions" }, actions) : null,
    ),
    h("div", { class: "card-body" }, body),
  );
}

export function stat(label, value, { hint = null, kind = null } = {}) {
  return h(
    "div",
    { class: "stat" },
    h("div", { class: "stat-label" }, label),
    h("div", { class: `stat-value ${kind ? `stat-${kind}` : ""}`.trim() }, value),
    hint ? h("div", { class: "stat-hint" }, hint) : null,
  );
}

export function kv(entries) {
  return h(
    "dl",
    { class: "kv" },
    ...entries.flatMap(([key, value]) => [
      h("dt", {}, key),
      h("dd", {}, value),
    ]),
  );
}

export function table({ columns, rows, empty = "Nothing to show", caption = null, rowClass = null }) {
  if (!rows.length) return emptyState(empty);
  const head = h(
    "thead",
    {},
    h(
      "tr",
      {},
      ...columns.map((column) =>
        h("th", { scope: "col", class: column.className ?? null }, column.label),
      ),
    ),
  );
  const body = h(
    "tbody",
    {},
    ...rows.map((row) =>
      h(
        "tr",
        { class: rowClass ? rowClass(row) : null },
        ...columns.map((column) =>
          h("td", { class: column.className ?? null }, column.render(row)),
        ),
      ),
    ),
  );
  return h(
    "div",
    { class: "table-wrap" },
    h(
      "table",
      { class: "data-table" },
      caption ? h("caption", { class: "sr-only" }, caption) : null,
      head,
      body,
    ),
  );
}

export function field({ label, control, hint = null, error = null, id = null, class: className = "" }) {
  const fieldId = id ?? control.id ?? nextId("field");
  control.id = fieldId;
  const describedBy = [];
  if (hint) describedBy.push(`${fieldId}-hint`);
  if (error) describedBy.push(`${fieldId}-error`);
  if (describedBy.length) {
    const existing = control.getAttribute("aria-describedby");
    control.setAttribute(
      "aria-describedby",
      [existing, ...describedBy].filter(Boolean).join(" "),
    );
  }
  if (error) control.setAttribute("aria-invalid", "true");
  return h(
    "div",
    { class: `field ${className}`.trim() },
    h("label", { for: fieldId, class: "field-label" }, label),
    control,
    hint ? h("div", { class: "field-hint", id: `${fieldId}-hint` }, hint) : null,
    error ? h("div", { class: "field-error", role: "alert", id: `${fieldId}-error` }, error) : null,
  );
}

export function checkboxField({ label, checked = false, onChange = null, hint = null }) {
  const input = h("input", { type: "checkbox", checked, on: onChange ? { change: onChange } : undefined });
  return h(
    "label",
    { class: "checkbox-field" },
    input,
    h("span", {}, label),
    hint ? h("span", { class: "field-hint" }, hint) : null,
  );
}

export function emptyState(title, description = null, action = null) {
  return h(
    "div",
    { class: "empty-state" },
    h("div", { class: "empty-title" }, title),
    description ? h("div", { class: "empty-description" }, description) : null,
    action ? h("div", { class: "empty-action" }, action) : null,
  );
}

export function loadingBlock(label = "Loading…") {
  return h(
    "div",
    { class: "loading", role: "status" },
    h("span", { class: "spinner", "aria-hidden": "true" }),
    h("span", {}, label),
  );
}

export function errorBanner(error, { onRetry = null, onDismiss = null } = {}) {
  const message = error?.message ?? String(error);
  const details = [];
  if (error?.status) details.push(`HTTP ${error.status}`);
  if (error?.leader) details.push(`leader node ${error.leader}`);
  return h(
    "div",
    { class: "error-banner", role: "alert" },
    h("div", { class: "error-main" }, h("strong", {}, "Request failed"), h("span", {}, message)),
    details.length ? h("div", { class: "error-details" }, details.join(" · ")) : null,
    h(
      "div",
      { class: "error-actions" },
      onRetry ? button("Retry", { variant: "secondary", onClick: onRetry }) : null,
      onDismiss ? button("Dismiss", { variant: "ghost", onClick: onDismiss }) : null,
    ),
  );
}

export function toast(message, kind = "info", timeout = 5000) {
  const container = document.getElementById("toasts");
  if (!container) return;
  const node = h("div", { class: `toast toast-${kind}`, role: "status" }, message);
  container.append(node);
  while (container.children.length > 4) container.firstElementChild.remove();
  window.setTimeout(() => node.remove(), timeout);
}

export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    toast("Copied", "ok", 1800);
  } catch {
    const area = h("textarea", { class: "sr-only" });
    area.value = text;
    document.body.append(area);
    area.select();
    document.execCommand("copy");
    area.remove();
    toast("Copied", "ok", 1800);
  }
}

export function copyButton(text, label = "Copy") {
  return button(label, { variant: "ghost", onClick: () => copyText(text) });
}

export function jsonBlock(value, { title = "JSON", downloadName = null } = {}) {
  const text = JSON.stringify(value, null, 2);
  const actions = h(
    "div",
    { class: "json-actions" },
    copyButton(text),
    downloadName ? button("Download", { variant: "ghost", onClick: () => download(downloadName, text) }) : null,
  );
  return h(
    "div",
    { class: "json-block" },
    h("div", { class: "json-head" }, h("span", {}, title), actions),
    h("pre", { class: "json-body" }, text),
  );
}

export function download(name, text, type = "application/json") {
  const blob = new Blob([text], { type });
  const url = URL.createObjectURL(blob);
  const anchor = h("a", { href: url, download: name });
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

export function openDialog({
  title,
  body,
  actions = [],
  wide = false,
  onClose = null,
  initialFocus = null,
}) {
  const titleId = nextId("dialog-title");
  const previous = document.activeElement;
  const errorBox = h("div", { class: "dialog-error", role: "alert", hidden: true });
  let closed = false;

  const close = () => {
    if (!closed) {
      closed = true;
      dialog.close();
    }
  };

  const api = {
    close,
    setError(message) {
      errorBox.textContent = message ?? "";
      errorBox.hidden = !message;
    },
    setBusy(busy) {
      for (const action of actionButtons) action.disabled = busy;
    },
    element: null,
  };

  const actionButtons = actions.map((action) =>
    button(action.label, {
      variant: action.variant ?? "secondary",
      onClick: async () => {
        api.setError(null);
        if (!action.onClick) {
          close();
          return;
        }
        const result = await action.onClick(api);
        if (result !== false) close();
      },
    }),
  );

  const dialog = h(
    "dialog",
    {
      class: `dialog ${wide ? "dialog-wide" : ""}`.trim(),
      "aria-labelledby": titleId,
      on: {
        close: () => {
          dialog.remove();
          if (previous instanceof HTMLElement) previous.focus();
          if (onClose) onClose();
        },
        keydown: (event) => {
          if (event.key === "Enter" && event.target.tagName !== "TEXTAREA" && event.target.tagName !== "BUTTON") {
            event.preventDefault();
            actionButtons[0]?.click();
          }
        },
      },
    },
    h(
      "div",
      { class: "dialog-head" },
      h("h2", { id: titleId }, title),
      button("Close", {
        variant: "ghost",
        title: "Close dialog",
        onClick: close,
      }),
    ),
    h("div", { class: "dialog-body" }, errorBox, body),
    h("div", { class: "dialog-actions" }, ...actionButtons),
  );

  api.element = dialog;
  document.body.append(dialog);
  dialog.showModal();
  const focusTarget = initialFocus ?? dialog.querySelector("input, textarea, select, button");
  focusTarget?.focus();
  return api;
}

export function confirmDialog({
  title,
  message,
  confirmLabel = "Confirm",
  danger = false,
  requireText = null,
}) {
  return new Promise((resolve) => {
    let settled = false;
    const input = requireText
      ? h("input", {
          type: "text",
          class: "input",
          autocomplete: "off",
          placeholder: requireText,
          "aria-label": `Type ${requireText} to confirm`,
        })
      : null;

    const body = h(
      "div",
      { class: "confirm-body" },
      h("p", {}, message),
      input
        ? field({
            label: `Type “${requireText}” to confirm`,
            control: input,
            hint: "This action cannot be undone.",
          })
        : null,
    );

    const dialog = openDialog({
      title,
      body,
      onClose: () => {
        if (!settled) {
          settled = true;
          resolve(false);
        }
      },
      actions: [
        {
          label: confirmLabel,
          variant: danger ? "danger" : "primary",
          onClick: (api) => {
            if (input && input.value.trim() !== requireText) {
              api.setError(`Type “${requireText}” exactly to continue.`);
              input.focus();
              return false;
            }
            settled = true;
            resolve(true);
            return true;
          },
        },
        {
          label: "Cancel",
          variant: "ghost",
          onClick: () => {
            settled = true;
            resolve(false);
            return true;
          },
        },
      ],
    });
    input?.focus();
    return dialog;
  });
}

export function sectionHeader(title, description = null, actions = null) {
  return h(
    "div",
    { class: "section-head" },
    h(
      "div",
      {},
      h("h1", { class: "page-title" }, title),
      description ? h("p", { class: "page-description" }, description) : null,
    ),
    actions ? h("div", { class: "section-actions" }, actions) : null,
  );
}

export function inlineError(error) {
  return h("div", { class: "inline-error", role: "alert" }, error?.message ?? String(error));
}
