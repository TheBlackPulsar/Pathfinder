import {
  GUIDE_GLOBAL_STALE_MS,
  GUIDE_LOCAL_STALE_MS,
  buildGuideChain,
  explainBundleCacheKey,
  fetchAnalysisData,
  fetchExplainAnchors,
  fetchExplainLocal,
  fetchExplainShap,
  fetchFeatureImportance,
  fetchGuideGlobal,
  fetchGuideLocal,
  guideLocalCacheKey,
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
    // Idle prefetch failures must not interrupt later queue items.
    return;
  }
}

let precacheTail = Promise.resolve();

/** Run idle prefetches one after another so guide work never races SHAP or Anchors. */
function enqueuePrecache(task) {
  const run = precacheTail.then(task, task);
  precacheTail = run.then(
    () => undefined,
    () => undefined,
  );
  return run;
}

async function prefetchGuideResults(queryClient, { partIds, getGuideTarget, signal, getExtraBusy, includeGlobal = true }) {
  const wrap = (opts) => ({ ...opts, getExtraBusy });

  // Same query keys as My Chain and Decision Patterns, so opening those tabs is instant.
  if (includeGlobal) {
  for (const partId of partIds) {
    await prefetchQuerySafe(
      queryClient,
      wrap({
        queryKey: ['guide-global', 'part', partId],
        queryFn: () => fetchGuideGlobal('part', partId),
        staleTime: GUIDE_GLOBAL_STALE_MS,
      }),
      signal,
    );
    if (signal.aborted) return;
  }

  await prefetchQuerySafe(
    queryClient,
    wrap({
      queryKey: ['guide-global', 'chain', 0],
      queryFn: () => fetchGuideGlobal('chain', 0),
      staleTime: GUIDE_GLOBAL_STALE_MS,
    }),
    signal,
  );
  if (signal.aborted) return;
  }

  const target = getGuideTarget?.();
  const candidatesByPart = target?.candidatesByPart;
  const chain = buildGuideChain(candidatesByPart, target?.userSelection);
  const partCount = Object.keys(candidatesByPart || {}).length;
  if (partCount === 0 || chain.length !== partCount) return;

  await prefetchQuerySafe(
    queryClient,
    wrap({
      queryKey: ['guide-local', guideLocalCacheKey(chain)],
      queryFn: () => fetchGuideLocal(chain, candidatesByPart),
      staleTime: GUIDE_LOCAL_STALE_MS,
    }),
    signal,
  );
}

/**
 * Warm Insights and Explain caches while the UI is idle.
 * Order: Insights → SHAP → local tree → Anchors (slowest) → guide pages.
 * Scout only: judge explanations are too expensive for background work.
 * @param {object} options
 * @param {import('@tanstack/react-query').QueryClient} options.queryClient
 * @param {number[]} options.partIds
 * @param {object[]} options.flatCandidates
 * @param {AbortSignal} options.signal
 * @param {() => boolean} [options.getExtraBusy]
 * @param {() => {candidatesByPart: object, userSelection: object}} [options.getGuideTarget]
 * @returns {Promise<void>}
 */
export async function runSupplyChainIdlePrecache({
  queryClient,
  partIds,
  flatCandidates,
  signal,
  getExtraBusy,
  getGuideTarget,
}) {
  return enqueuePrecache(() =>
    runSupplyChainIdlePrecacheBody({
      queryClient,
      partIds,
      flatCandidates,
      signal,
      getExtraBusy,
      getGuideTarget,
    }),
  );
}

async function runSupplyChainIdlePrecacheBody({
  queryClient,
  partIds,
  flatCandidates,
  signal,
  getExtraBusy,
  getGuideTarget,
}) {
  const wrap = (opts) => ({ ...opts, getExtraBusy });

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

  // Scout only: judge SHAP/ALE would saturate the API during idle time.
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

  // Anchors last: slowest endpoint and only needed for dashboard candidates.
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

  await prefetchGuideResults(queryClient, { partIds, getGuideTarget, signal, getExtraBusy });
}

/**
 * Prefetch only the My Chain explanation for the current selection.
 * @param {object} options
 * @param {import('@tanstack/react-query').QueryClient} options.queryClient
 * @param {Record<number, object[]>} options.candidatesByPart
 * @param {Record<number, string>} options.userSelection
 * @param {AbortSignal} options.signal
 * @param {() => boolean} [options.getExtraBusy]
 * @returns {Promise<void>}
 */
export function prefetchGuideLocalForSelection({
  queryClient,
  candidatesByPart,
  userSelection,
  signal,
  getExtraBusy,
}) {
  return enqueuePrecache(() =>
    prefetchGuideResults(queryClient, {
      partIds: [],
      getGuideTarget: () => ({ candidatesByPart, userSelection }),
      signal,
      getExtraBusy,
      includeGlobal: false,
    }),
  );
}
