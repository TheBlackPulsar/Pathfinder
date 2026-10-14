import { API_V1_BASE } from './apiConfig';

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

// POST-Explain hat keinen natürlichen Cache-Key — Supplier-Features reichen als Fingerprint
export function explainBundleCacheKey(modelType, partId, body) {
  if (!body || typeof body !== 'object') return `${modelType}:${partId}:empty`;
  const segments = SCOUT_EXPLAIN_KEYS.filter((k) => body[k] !== undefined && body[k] !== null).map(
    (k) => `${k}:${body[k]}`
  );
  return `${modelType}:${partId}:${segments.join('|')}`;
}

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

export async function fetchSettingsPayload() {
  const res = await fetch(`${API_V1_BASE}/settings`);
  if (!res.ok) throw new Error('settings failed');
  return res.json();
}

export async function fetchGpiData() {
  const res = await fetch(`${API_V1_BASE}/gpi_data`);
  if (!res.ok) throw new Error('gpi failed');
  return res.json();
}

export async function fetchWorldGeoJson() {
  const res = await fetch('/ne_50m_admin_0_countries.json');
  if (!res.ok) throw new Error('world geo failed');
  return res.json();
}

export async function fetchSampleScout() {
  const res = await fetch(`${API_V1_BASE}/sample_data?model_type=scout`);
  if (!res.ok) throw new Error('sample scout failed');
  return res.json();
}

export async function fetchFeatureImportance(modelType, partId = 1) {
  const partQP = modelType === 'scout' ? `&part_id=${partId}` : '';
  const res = await fetch(`${API_V1_BASE}/feature_importance?model_type=${modelType}${partQP}`);
  if (!res.ok) throw new Error('feature_importance failed');
  return res.json();
}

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

export function fetchExplainShap(body, modelType, partId) {
  return postExplain('/shap_values', body, modelType, partId);
}

export function fetchExplainLocal(body, modelType, partId) {
  return postExplain('/explainlocal', body, modelType, partId);
}

export function fetchExplainAnchors(body, modelType, partId) {
  return postExplain('/explain_anchors', body, modelType, partId);
}

export const GUIDE_LOCAL_STALE_MS = 5 * 60 * 1000;
export const GUIDE_GLOBAL_STALE_MS = 30 * 60 * 1000;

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

export function guideLocalCacheKey(chain) {
  return chain.map((row) => `${row.part_id}:${row.supplier_name}`).join('|');
}

export async function fetchGuideLocal(chain, candidates) {
  const res = await fetch(`${API_V1_BASE}/guide/local`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ chain, candidates }),
  });
  if (!res.ok) throw new Error('The explanation could not be prepared.');
  return res.json();
}

export async function fetchGuideGlobal(scope, partId = 1) {
  const params = new URLSearchParams({ scope, part_id: String(partId) });
  const res = await fetch(`${API_V1_BASE}/guide/global?${params.toString()}`);
  if (!res.ok) throw new Error('The overview could not be prepared.');
  return res.json();
}

// Nach Train/Upload sonst veraltete SHAP- und Dashboard-Queries im Cache
export function invalidateSupplyChainCaches(qc) {
  qc.invalidateQueries({ queryKey: ['dashboard'] });
  qc.invalidateQueries({ queryKey: ['feature_importance'] });
  qc.invalidateQueries({ queryKey: ['confusion_matrix'] });
  qc.invalidateQueries({ queryKey: ['analysis_data'] });
  qc.invalidateQueries({ queryKey: ['explain'] });
  qc.invalidateQueries({ queryKey: ['sampleData'] });
  qc.invalidateQueries({ queryKey: ['guide-local'] });
  qc.invalidateQueries({ queryKey: ['guide-global'] });
}
