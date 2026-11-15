// ═══════════════════════════════════════════════════════════════════════════
//  WikiMind Dashboard — API Client
//  Fetch wrappers for backend endpoints.
// ═══════════════════════════════════════════════════════════════════════════

const API_BASE = window.location.origin;
const API_KEY_STORAGE = 'wikimind_api_key';
// Set when the user dismisses the prompt, so auto-refresh does not nag.
let keyPromptDeclined = false;

/**
 * GET a JSON endpoint. When the backend has API_KEY set, the key is asked for
 * once (on the first 401) and kept in sessionStorage for this tab only.
 */
async function getJson(path, label) {
  try {
    const request = () => {
      const key = sessionStorage.getItem(API_KEY_STORAGE);
      return fetch(`${API_BASE}${path}`, { headers: key ? { 'X-API-Key': key } : {} });
    };

    let res = await request();
    if (res.status === 401 && !keyPromptDeclined) {
      sessionStorage.removeItem(API_KEY_STORAGE);
      const entered = window.prompt('WikiMind API key required to view the dashboard:');
      if (entered) {
        sessionStorage.setItem(API_KEY_STORAGE, entered.trim());
        res = await request();
      } else {
        keyPromptDeclined = true;
      }
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    console.warn(`Failed to fetch ${label}:`, err);
    return null;
  }
}

/**
 * Fetch aggregated dashboard metrics.
 * @returns {Promise<Object>} { summary, recent_traces }
 */
export function fetchMetrics() {
  return getJson('/api/metrics', '/api/metrics');
}

/**
 * Fetch full trace list.
 * @param {number} limit - max traces to return
 * @returns {Promise<Object>} { traces }
 */
export function fetchTraces(limit = 100) {
  return getJson(`/api/traces?limit=${encodeURIComponent(limit)}`, '/api/traces');
}

/**
 * Fetch evaluation benchmark results.
 * @returns {Promise<Object>} { results }
 */
export function fetchEvalResults() {
  return getJson('/api/eval-results', '/api/eval-results');
}

/**
 * Fetch component health status.
 * @returns {Promise<Object>} { status, components }
 */
export function fetchHealth() {
  return getJson('/health', '/health');
}
