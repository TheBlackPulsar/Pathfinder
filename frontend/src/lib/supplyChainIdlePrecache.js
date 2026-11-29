import {
  GUIDE_GLOBAL_STALE_MS,
  GUIDE_LOCAL_STALE_MS,
  buildGuideChain,
  explainBundleCacheKey,
  fetchAnalysisData,
  fetchConfusionMatrix,
  fetchExplainAnchors,
  fetchExplainLocal,
  fetchExplainShap,
  fetchFeatureImportance,
  fetchGpiData,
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
 * Warm the views people open first, then the remaining explanations.
 * Order: My Chain and Decision Patterns, confusion matrices, the default
 * Decision Logic row, the other candidates, ALE curves, then GPI.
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

const EXPLAIN_FETCHERS = {
  shap: fetchExplainShap,
  local: fetchExplainLocal,
  anchors: fetchExplainAnchors,
};

async function prefetchWhenIdle(queryClient, signal, getExtraBusy, queryKey, queryFn, staleTime) {
  await prefetchQuerySafe(
    queryClient,
    { getExtraBusy, queryKey, queryFn, staleTime },
    signal,
  );
}

async function prefetchExplainKinds(queryClient, signal, getExtraBusy, candidate) {
  const partId = candidate.part_id || 1;
  const body = { ...candidate };
  const modelType = 'scout';
  const cacheKey = explainBundleCacheKey(modelType, partId, body);
  for (const kind of ['shap', 'local', 'anchors']) {
    if (signal.aborted) return;
    await yieldToBrowser();
    await prefetchWhenIdle(
      queryClient,
      signal,
      getExtraBusy,
      ['explain', kind, modelType, partId, cacheKey],
      () => EXPLAIN_FETCHERS[kind](body, modelType, partId),
      STALE_EXPLAIN,
    );
  }
}

async function prefetchConfusionMatrices(queryClient, signal, getExtraBusy, partIds) {
  for (const partId of partIds) {
    await prefetchWhenIdle(
      queryClient,
      signal,
      getExtraBusy,
      ['confusion_matrix', 'scout', partId],
      () => fetchConfusionMatrix('scout', partId),
      STALE_INSIGHTS,
    );
    if (signal.aborted) return;
  }
  await prefetchWhenIdle(
    queryClient,
    signal,
    getExtraBusy,
    ['confusion_matrix', 'judge', 'judge'],
    () => fetchConfusionMatrix('judge'),
    STALE_INSIGHTS,
  );
}

async function prefetchScoutExplanations(queryClient, signal, getExtraBusy, flatCandidates) {
  // Decision Logic opens on part 1's first supplier, so that row is warmed before the other 24.
  const defaultRow = flatCandidates.find((row) => Number(row.part_id) === 1) || flatCandidates[0];
  if (defaultRow) {
    await prefetchExplainKinds(queryClient, signal, getExtraBusy, defaultRow);
  }
  if (signal.aborted) return;
  for (const candidate of flatCandidates) {
    if (candidate === defaultRow) continue;
    await prefetchExplainKinds(queryClient, signal, getExtraBusy, candidate);
    if (signal.aborted) return;
  }
}

async function prefetchScoutFeatureEffects(queryClient, signal, getExtraBusy, partIds) {
  // Scout only: judge ALE would saturate the API during idle time.
  for (const partId of partIds) {
    await prefetchWhenIdle(
      queryClient,
      signal,
      getExtraBusy,
      ['feature_importance', 'scout', partId],
      () => fetchFeatureImportance('scout', partId),
      STALE_INSIGHTS,
    );
    if (signal.aborted) return;
    const importance = queryClient.getQueryData(['feature_importance', 'scout', partId]);
    const featureNames = importance && typeof importance === 'object' ? Object.keys(importance) : [];
    for (const name of featureNames) {
      await yieldToBrowser();
      await prefetchWhenIdle(
        queryClient,
        signal,
        getExtraBusy,
        ['analysis_data', name, 'scout', partId],
        () => fetchAnalysisData(name, 'scout', partId),
        STALE_INSIGHTS,
      );
      if (signal.aborted) return;
    }
  }
}

async function runSupplyChainIdlePrecacheBody({
  queryClient,
  partIds,
  flatCandidates,
  signal,
  getExtraBusy,
  getGuideTarget,
}) {
  const firstPartId = partIds[0];
  await prefetchGuideResults(queryClient, {
    partIds: firstPartId == null ? [] : [firstPartId],
    getGuideTarget,
    signal,
    getExtraBusy,
  });
  if (signal.aborted) return;

  await prefetchConfusionMatrices(queryClient, signal, getExtraBusy, partIds);
  if (signal.aborted) return;

  await prefetchScoutExplanations(queryClient, signal, getExtraBusy, flatCandidates);
  if (signal.aborted) return;

  await prefetchScoutFeatureEffects(queryClient, signal, getExtraBusy, partIds);
  if (signal.aborted) return;

  const laterParts = partIds.filter((partId) => partId !== firstPartId);
  if (laterParts.length > 0) {
    await prefetchGuideResults(queryClient, {
      partIds: laterParts,
      getGuideTarget,
      signal,
      getExtraBusy,
    });
  }
  if (signal.aborted) return;

  await prefetchWhenIdle(queryClient, signal, getExtraBusy, ['gpi_data'], fetchGpiData, Infinity);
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
