const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api/v1";

/**
 * Perform an HTTP request against the SupportIQ backend API.
 * @param {string} path - Endpoint path relative to API_BASE_URL (e.g. "/health").
 * @param {RequestInit} [options] - Fetch options.
 * @returns {Promise<any>} Parsed JSON response.
 */
export async function apiRequest(path, options = {}) {
  const url = `${API_BASE_URL}${path}`;
  const response = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...options.headers,
    },
    ...options,
  });

  if (!response.ok) {
    const errorBody = await response.json().catch(() => ({}));
    const message =
      errorBody?.error?.message || `Request failed with status ${response.status}`;
    throw new Error(message);
  }

  return response.json();
}

export function fetchHealth() {
  return apiRequest("/health");
}
