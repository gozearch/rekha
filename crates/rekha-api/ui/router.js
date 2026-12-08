// Hash routing keeps refreshs and shared links working without a server-side
// catch-all: the document is always `/ui/`, and the fragment selects the view.

export function parseHash(hash = window.location.hash) {
  const raw = hash.replace(/^#/, "");
  const path = raw.startsWith("/") ? raw : `/${raw}`;
  const parts = path.split("/").filter(Boolean);
  if (parts.length === 0 || parts[0] === "overview") return { name: "overview" };
  if (parts[0] === "cluster") return { name: "cluster" };
  if (parts[0] === "collections") {
    return parts[1]
      ? { name: "collection", id: decodeURIComponent(parts[1]) }
      : { name: "collections" };
  }
  if (parts[0] === "diagnostics") return { name: "diagnostics" };
  return { name: "notFound", path };
}

export function navigate(path) {
  const next = path.startsWith("#") ? path : `#${path.startsWith("/") ? "" : "/"}${path}`;
  if (window.location.hash === next) {
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  } else {
    window.location.hash = next;
  }
}

export function onRoute(listener) {
  const handler = () => listener(parseHash());
  window.addEventListener("hashchange", handler);
  return () => window.removeEventListener("hashchange", handler);
}
