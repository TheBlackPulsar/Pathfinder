import { API_V1_BASE } from './apiConfig';

/** @typedef {import('../types/supplyChain.js').SupplierRow} SupplierRow */
/** @typedef {import('../types/supplyChain.js').EvaluationResult} EvaluationResult */
/** @typedef {import('../types/supplyChain.js').GuideLocalResult} GuideLocalResult */
/** @typedef {import('../types/supplyChain.js').GuideGlobalResult} GuideGlobalResult */
/** @typedef {import('../types/supplyChain.js').SettingsPayload} SettingsPayload */

const SCOUT_EXPLAIN_KEYS = [
  'part_id',
  'part_name',
  'price',
  'reliability',
  'lead_time_days',
  'country_risk',
  'co2_per_unit',
  'discount_threshold',
  'discount_percent',
];

/**
 * Build a cache fingerprint for SHAP / local / Anchors POSTs.
 * Those endpoints have no natural GET key, so supplier fields become the key.
 * @param {string} modelType
 * @param {number} partId
 * @param {object} body
 * @returns {string}
 */
export function explainBundleCacheKey(modelType, partId, body) {
  if (!body || typeof body !== 'object') return `${modelType}:${partId}:empty`;
  const segments = SCOUT_EXPLAIN_KEYS.filter((k) => body[k] !== undefined && body[k] !== null).map(
    (k) => `${k}:${body[k]}`
  );
  return `${modelType}:${partId}:${segments.join('|')}`;
}

/**
 * Load the recommended chain and the five proposals of every part.
 * @returns {Promise<{optimize: EvaluationResult, proposals: object[]}>}
 */
export async function fetchDashboard() {
  const [optimize, ...proposalResults] = await Promise.all([
    fetch(`${API_V1_BASE}/optimize`, { method: 'POST' }).then(async (res) => {
      if (!res.ok) throw new Error('optimize failed');
      return res.json();
    }),
    ...[1, 2, 3, 4, 5].map((pId) =>
      fetch(`${API_V1_BASE}/proposals/${pId}`).then(async (res) => {
        if (!res.ok) throw new Error(`proposals ${pId} failed`);
        return res.json();
      })
    ),
  ]);
  return { optimize, proposals: proposalResults };
}

/**
 * Load settings as parsed data plus the raw YAML text.
 * @returns {Promise<SettingsPayload>}
 */
export async function fetchSettingsPayload() {
  const res = await fetch(`${API_V1_BASE}/settings`);
  if (!res.ok) throw new Error('settings failed');
  return res.json();
}

/**
 * Load the CARTO tile template for the route map.
 * @returns {Promise<{tileUrl: string}>}
 */
export async function fetchMapBasemap() {
  const res = await fetch(`${API_V1_BASE}/map/basemap`);
  if (!res.ok) throw new Error('basemap failed');
  return res.json();
}

/**
 * Load Global Peace Index scores for the map.
 * @returns {Promise<object>}
 */
export async function fetchGpiData() {
  const res = await fetch(`${API_V1_BASE}/gpi_data`);
  if (!res.ok) throw new Error('gpi failed');
  return res.json();
}

/**
 * Load the world countries GeoJSON used by Localization.
 * @returns {Promise<object>}
 */
export async function fetchWorldGeoJson() {
  const res = await fetch('/ne_50m_admin_0_countries.json');
  if (!res.ok) throw new Error('world geo failed');
  return res.json();
}

/**
 * Load one random scout sample for the expert views.
 * @returns {Promise<object>}
 */
export async function fetchSampleScout() {
  const res = await fetch(`${API_V1_BASE}/sample_data?model_type=scout`);
  if (!res.ok) throw new Error('sample scout failed');
  return res.json();
}

/**
 * Load the confusion matrix stored with the trained models.
 * @param {string} modelType
 * @param {number} [partId=1]
 * @returns {Promise<object>}
 */
export async function fetchConfusionMatrix(modelType, partId = 1) {
  const partQP = modelType === 'scout' ? `&part_id=${partId}` : '';
  const res = await fetch(`${API_V1_BASE}/confusion_matrix?model_type=${modelType}${partQP}`);
  if (!res.ok) throw new Error('confusion_matrix failed');
  return res.json();
}

/**
 * Load feature importances for a scout or the judge.
 * @param {string} modelType
 * @param {number} [partId=1]
 * @returns {Promise<object>}
 */
export async function fetchFeatureImportance(modelType, partId = 1) {
  const partQP = modelType === 'scout' ? `&part_id=${partId}` : '';
  const res = await fetch(`${API_V1_BASE}/feature_importance?model_type=${modelType}${partQP}`);
  if (!res.ok) throw new Error('feature_importance failed');
  return res.json();
}

/**
 * Load the ALE / categorical effect curve of one feature.
 * @param {string} featureName
 * @param {string} modelType
 * @param {number} [partId=1]
 * @returns {Promise<object>}
 */
export async function fetchAnalysisData(featureName, modelType, partId = 1) {
  const params = new URLSearchParams({
    feature_name: featureName,
    model_type: modelType,
    part_id: String(partId),
  });
  const res = await fetch(`${API_V1_BASE}/analysis_data?${params.toString()}`);
  if (!res.ok) throw new Error('analysis_data failed');
  return res.json();
}

async function postExplain(path, body, modelType, partId) {
  const queryPath = `?model_type=${modelType}&part_id=${partId}`;
  const res = await fetch(`${API_V1_BASE}${path}${queryPath}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${path} failed`);
  return res.json();
}

/**
 * Request SHAP values for one supplier or chain feature row.
 * @param {object} body
 * @param {string} modelType
 * @param {number} partId
 * @returns {Promise<object>}
 */
export function fetchExplainShap(body, modelType, partId) {
  return postExplain('/shap_values', body, modelType, partId);
}

/**
 * Request the local surrogate tree for one supplier or chain feature row.
 * @param {object} body
 * @param {string} modelType
 * @param {number} partId
 * @returns {Promise<object>}
 */
export function fetchExplainLocal(body, modelType, partId) {
  return postExplain('/explainlocal', body, modelType, partId);
}

/**
 * Request the Anchors rule for one supplier or chain feature row.
 * @param {object} body
 * @param {string} modelType
 * @param {number} partId
 * @returns {Promise<object>}
 */
export function fetchExplainAnchors(body, modelType, partId) {
  return postExplain('/explain_anchors', body, modelType, partId);
}

/** How long My Chain explanations stay fresh in the cache. */
export const GUIDE_LOCAL_STALE_MS = 5 * 60 * 1000;

/** How long Decision Patterns explanations stay fresh in the cache. */
export const GUIDE_GLOBAL_STALE_MS = 30 * 60 * 1000;

/**
 * Resolve the selected supplier row for every part from the dashboard state.
 * @param {Record<number, SupplierRow[]>} candidatesByPart
 * @param {Record<number, string>} userSelection
 * @returns {SupplierRow[]}
 */
export function buildGuideChain(candidatesByPart, userSelection) {
  return Object.keys(candidatesByPart || {})
    .map(Number)
    .sort((a, b) => a - b)
    .map((partId) => {
      const name = userSelection?.[partId];
      return (candidatesByPart[partId] || []).find((row) => row.supplier_name === name) || null;
    })
    .filter(Boolean);
}

/**
 * Cache key for a My Chain explanation.
 * @param {object[]} chain
 * @returns {string}
 */
export function guideLocalCacheKey(chain) {
  return chain.map((row) => `${row.part_id}:${row.supplier_name}`).join('|');
}

/**
 * Explain the user's current chain for the My Chain page.
 * @param {SupplierRow[]} chain
 * @param {Record<number, SupplierRow[]>} candidates
 * @returns {Promise<GuideLocalResult>}
 */
export async function fetchGuideLocal(chain, candidates) {
  const res = await fetch(`${API_V1_BASE}/guide/local`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ chain, candidates }),
  });
  if (!res.ok) throw new Error('The explanation could not be prepared.');
  return res.json();
}

/**
 * Explain how one part or full chains are judged for Decision Patterns.
 * @param {string} scope
 * @param {number} [partId=1]
 * @returns {Promise<GuideGlobalResult>}
 */
export async function fetchGuideGlobal(scope, partId = 1) {
  const params = new URLSearchParams({ scope, part_id: String(partId) });
  const res = await fetch(`${API_V1_BASE}/guide/global?${params.toString()}`);
  if (!res.ok) throw new Error('The overview could not be prepared.');
  return res.json();
}

/**
 * Drop dashboard, expert and guide caches after train or CSV upload.
 * @param {import('@tanstack/react-query').QueryClient} qc
 */
export function invalidateSupplyChainCaches(qc) {
  qc.invalidateQueries({ queryKey: ['dashboard'] });
  qc.invalidateQueries({ queryKey: ['feature_importance'] });
  qc.invalidateQueries({ queryKey: ['confusion_matrix'] });
  qc.invalidateQueries({ queryKey: ['analysis_data'] });
  qc.invalidateQueries({ queryKey: ['explain'] });
  qc.invalidateQueries({ queryKey: ['sampleData'] });
  qc.invalidateQueries({ queryKey: ['guide-local'] });
  qc.invalidateQueries({ queryKey: ['guide-global'] });
  qc.invalidateQueries({ queryKey: ['evaluate'] });
}
