// Client-side mirror of the server's permission check. It only drives which
// controls are offered; the server remains the authority and every mutation is
// still sent through RBAC.

export function can(permissions, action, tenant = null, database = null) {
  if (!Array.isArray(permissions)) return false;
  return permissions.some((permission) => {
    if (permission.action !== "*" && permission.action !== action) return false;
    if (permission.tenant !== null && permission.tenant !== undefined) {
      if (permission.tenant !== tenant) return false;
    }
    // The server ignores a database scope when the permission is tenant-wide.
    if (
      permission.tenant !== null &&
      permission.tenant !== undefined &&
      permission.database !== null &&
      permission.database !== undefined
    ) {
      if (permission.database !== database) return false;
    }
    return true;
  });
}

export function canAny(permissions, actions, tenant = null, database = null) {
  return actions.some((action) => can(permissions, action, tenant, database));
}

export function permissionText(permission) {
  const action = permission.action === "*" ? "all actions" : permission.action;
  if (permission.tenant && permission.database) return `${action} · ${permission.tenant}/${permission.database}`;
  if (permission.tenant) return `${action} · ${permission.tenant}/*`;
  return `${action} · all namespaces`;
}
