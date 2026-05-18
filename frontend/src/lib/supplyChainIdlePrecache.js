import {
  explainBundleCacheKey,
  fetchAnalysisData,
  fetchExplainAnchors,
  fetchExplainLocal,
  fetchExplainShap,
  fetchFeatureImportance,
} from './backendApi';

const PREFETCH_META = { prefetch: true };

const STALE_INSIGHTS = 30 * 60 * 1000;
const STALE_EXPLAIN = 15 * 60 * 1000;

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function yieldToBrowser() {
  return new Promise((resolve) => {
    if (typeof requestIdleCallback === 'function') {
      requestIdleCallback(() => resolve(), { timeout: 600 });
    } else {
      setTimeout(resolve, 0);
    }
  });
}

function isUserOrForegroundFetching(queryClient) {
  return queryClient.isFetching({
    predicate: (query) => query.meta?.prefetch !== true,
  });
}

async function waitUntilIdleSlot(queryClient, getExtraBusy, signal) {
  while (!signal.aborted) {
    if (getExtraBusy?.()) {
      await sleep(120);
      continue;
    }
    if (isUserOrForegroundFetching(queryClient)) {
      await sleep(80);
      continue;
    }
    return;
  }
}

async function prefetchQuerySafe(queryClient, options, signal) {
  if (signal.aborted) return;
  const { getExtraBusy, ...queryOptions } = options;
  await waitUntilIdleSlot(queryClient, getExtraBusy, signal);
  if (signal.aborted) return;
  try {
    await queryClient.prefetchQuery({
      ...queryOptions,
      meta: PREFETCH_META,
    });
  } catch {
    // best-effort precache
  }
}

/**
 * Background precache: scout-only — ALE/categorical (analysis_data) per part, then SHAP +
 * explainlocal + anchors for dashboard candidates. Judge explain endpoints are not prefetched.
 */
export async function runSupplyChainIdlePrecache({
  queryClient,
  partIds,
  flatCandidates,
  signal,
  getExtraBusy,
}) {
  const wrap = (opts) => ({ ...opts, getExtraBusy });

  // —— Phase 1: ALE + categorical (analysis_data) for every scout part ——
  for (const partId of partIds) {
    await prefetchQuerySafe(
      queryClient,
      wrap({
        queryKey: ['feature_importance', 'scout', partId],
        queryFn: () => fetchFeatureImportance('scout', partId),
        staleTime: STALE_INSIGHTS,
      }),
      signal,
    );
    if (signal.aborted) return;
    const imp = queryClient.getQueryData(['feature_importance', 'scout', partId]);
    const featureNames = imp && typeof imp === 'object' ? Object.keys(imp) : [];
    for (const name of featureNames) {
      await yieldToBrowser();
      await prefetchQuerySafe(
        queryClient,
        wrap({
          queryKey: ['analysis_data', name, 'scout', partId],
          queryFn: () => fetchAnalysisData(name, 'scout', partId),
          staleTime: STALE_INSIGHTS,
        }),
        signal,
      );
      if (signal.aborted) return;
    }
  }

  // —— Phase 2: SHAP + decision trees (explainlocal) — scout only ——
  const models = ['scout'];
  for (const cand of flatCandidates) {
    if (signal.aborted) return;
    const partId = cand.part_id || 1;
    const body = { ...cand };
    for (const modelType of models) {
      const mk = explainBundleCacheKey(modelType, partId, body);
      await yieldToBrowser();
      await prefetchQuerySafe(
        queryClient,
        wrap({
          queryKey: ['explain', 'shap', modelType, partId, mk],
          queryFn: () => fetchExplainShap(body, modelType, partId),
          staleTime: STALE_EXPLAIN,
        }),
        signal,
      );
    }
  }

  for (const cand of flatCandidates) {
    if (signal.aborted) return;
    const partId = cand.part_id || 1;
    const body = { ...cand };
    for (const modelType of models) {
      const mk = explainBundleCacheKey(modelType, partId, body);
      await yieldToBrowser();
      await prefetchQuerySafe(
        queryClient,
        wrap({
          queryKey: ['explain', 'local', modelType, partId, mk],
          queryFn: () => fetchExplainLocal(body, modelType, partId),
          staleTime: STALE_EXPLAIN,
        }),
        signal,
      );
    }
  }

  // —— Phase 3: anchors (scout only; dashboard candidates — not random scout sample) ——
  for (const cand of flatCandidates) {
    if (signal.aborted) return;
    const partId = cand.part_id || 1;
    const body = { ...cand };
    for (const modelType of models) {
      const mk = explainBundleCacheKey(modelType, partId, body);
      await yieldToBrowser();
      await prefetchQuerySafe(
        queryClient,
        wrap({
          queryKey: ['explain', 'anchors', modelType, partId, mk],
          queryFn: () => fetchExplainAnchors(body, modelType, partId),
          staleTime: STALE_EXPLAIN,
        }),
        signal,
      );
    }
  }
}
