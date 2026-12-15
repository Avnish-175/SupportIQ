const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api/v1";

const TOKEN_STORAGE_KEY = "supportiq_access_token";

export function getAuthToken() {
  return localStorage.getItem(TOKEN_STORAGE_KEY);
}

export function setAuthToken(token) {
  localStorage.setItem(TOKEN_STORAGE_KEY, token);
}

export function clearAuthToken() {
  localStorage.removeItem(TOKEN_STORAGE_KEY);
}

/**
 * Perform an HTTP request against the SupportIQ backend API.
 * @param {string} path - Endpoint path relative to API_BASE_URL.
 * @param {RequestInit} [options] - Fetch options.
 * @returns {Promise<any>} Parsed JSON response.
 */
export async function apiRequest(path, options = {}) {
  const url = `${API_BASE_URL}${path}`;
  const token = getAuthToken();

  const headers = {
    "Content-Type": "application/json",
    ...options.headers,
  };

  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  const response = await fetch(url, { ...options, headers });

  if (!response.ok) {
    const errorBody = await response.json().catch(() => ({}));
    const message =
      errorBody?.error?.message || `Request failed with status ${response.status}`;
    const error = new Error(message);
    error.status = response.status;
    error.code = errorBody?.error?.code;
    throw error;
  }

  return response.json();
}

export function fetchHealth() {
  return apiRequest("/health");
}

export function loginUser(payload) {
  return apiRequest("/auth/login", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function registerUser(payload) {
  return apiRequest("/auth/register", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchCurrentUser() {
  return apiRequest("/auth/me");
}

export function fetchOrganizations() {
  return apiRequest("/organizations");
}

export function createOrganization(payload) {
  return apiRequest("/organizations", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchOrganizationMembers(organizationId) {
  return apiRequest(`/organizations/${organizationId}/members`);
}

export function updateOrganization(organizationId, payload) {
  return apiRequest(`/organizations/${organizationId}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export function addOrganizationAgent(organizationId, payload) {
  return apiRequest(`/organizations/${organizationId}/agents`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function registerCustomerForOrganization(organizationSlug, payload) {
  return apiRequest(`/organizations/${organizationSlug}/customers/register`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchDepartments(organizationId) {
  return apiRequest(`/organizations/${organizationId}/departments`);
}

export function createDepartment(organizationId, payload) {
  return apiRequest(`/organizations/${organizationId}/departments`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function updateDepartment(organizationId, departmentId, payload) {
  return apiRequest(`/organizations/${organizationId}/departments/${departmentId}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export function fetchTicketSummary(organizationId) {
  return apiRequest(`/organizations/${organizationId}/tickets/summary`);
}

export function fetchTickets(organizationId, params = {}) {
  const query = new URLSearchParams();
  if (params.status) query.set("status", params.status);
  if (params.assigned) query.set("assigned", params.assigned);
  if (params.priority) query.set("priority", params.priority);
  if (params.department_id) query.set("department_id", params.department_id);
  if (params.search) query.set("search", params.search);
  if (params.limit !== undefined) query.set("limit", String(params.limit));
  if (params.offset !== undefined) query.set("offset", String(params.offset));
  const qs = query.toString();
  return apiRequest(`/organizations/${organizationId}/tickets${qs ? `?${qs}` : ""}`);
}

export function fetchTicketAuditLogs(organizationId, ticketId) {
  return apiRequest(`/organizations/${organizationId}/tickets/${ticketId}/audit-logs`);
}

export function createTicket(organizationId, payload) {
  return apiRequest(`/organizations/${organizationId}/tickets`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchTicket(organizationId, ticketId) {
  return apiRequest(`/organizations/${organizationId}/tickets/${ticketId}`);
}

export function updateTicket(organizationId, ticketId, payload) {
  return apiRequest(`/organizations/${organizationId}/tickets/${ticketId}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export function assignTicket(organizationId, ticketId, payload) {
  return apiRequest(`/organizations/${organizationId}/tickets/${ticketId}/assign`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function resolveTicket(organizationId, ticketId) {
  return apiRequest(`/organizations/${organizationId}/tickets/${ticketId}/resolve`, {
    method: "POST",
  });
}

export function closeTicket(organizationId, ticketId) {
  return apiRequest(`/organizations/${organizationId}/tickets/${ticketId}/close`, {
    method: "POST",
  });
}

export function reopenTicket(organizationId, ticketId) {
  return apiRequest(`/organizations/${organizationId}/tickets/${ticketId}/reopen`, {
    method: "POST",
  });
}

export function fetchTicketMessages(organizationId, ticketId) {
  return apiRequest(`/organizations/${organizationId}/tickets/${ticketId}/messages`);
}

export function createTicketMessage(organizationId, ticketId, payload) {
  return apiRequest(`/organizations/${organizationId}/tickets/${ticketId}/messages`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runTicketAITriage(organizationId, ticketId) {
  return apiRequest(`/organizations/${organizationId}/tickets/${ticketId}/ai-triage`, {
    method: "POST",
  });
}

export function fetchModelVersions(organizationId) {
  return apiRequest(`/organizations/${organizationId}/models`);
}

export function registerModelVersion(organizationId, payload) {
  return apiRequest(`/organizations/${organizationId}/models`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function activateModelVersion(organizationId, modelId) {
  return apiRequest(`/organizations/${organizationId}/models/${modelId}/activate`, {
    method: "POST",
  });
}

export function deactivateModelVersion(organizationId, modelId) {
  return apiRequest(`/organizations/${organizationId}/models/${modelId}/deactivate`, {
    method: "POST",
  });
}
