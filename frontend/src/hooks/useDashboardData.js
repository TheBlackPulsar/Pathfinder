import { useEffect, useMemo, useRef, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';

import { API_V1_BASE } from '../lib/apiConfig';
import { buildGuideChain, fetchDashboard, guideLocalCacheKey } from '../lib/backendApi';
import { prefetchGuideLocalForSelection, runSupplyChainIdlePrecache } from '../lib/supplyChainIdlePrecache';

/**
 * Dashboard supplier lists, the current selection and chain scoring.
 * @param {import('react').MutableRefObject<boolean>} userBackendBusyRef
 * @returns {{
 *   data: Record<number, object[]>,
 *   aiChoice: Record<number, string>,
 *   userSelection: Record<number, string>,
 *   setUserSelection: import('react').Dispatch<import('react').SetStateAction<Record<number, string>>>,
 *   evaluation: object | null,
 *   aiEvaluation: object | null,
 *   isEvaluating: boolean,
 *   isLoading: boolean,
 *   dashboardPartIds: number[],
 *   scoutPartLabelsById: Record<number, string>,
 *   runEvaluation: (selection: Record<number, string>) => Promise<void>,
 *   dashboardQuery: import('@tanstack/react-query').UseQueryResult,
 * }}
 */
export function useDashboardData(userBackendBusyRef) {
  const queryClient = useQueryClient();
  const [data, setData] = useState({});
  const [aiChoice, setAiChoice] = useState({});
  const [userSelection, setUserSelection] = useState({});
  const [evaluation, setEvaluation] = useState(null);
  const [aiEvaluation, setAiEvaluation] = useState(null);
  const [isEvaluating, setIsEvaluating] = useState(false);

  const dashboardQuery = useQuery({
    queryKey: ['dashboard'],
    queryFn: fetchDashboard,
    staleTime: 5 * 60 * 1000,
  });

  const isLoading = dashboardQuery.isPending && !dashboardQuery.data;

  useEffect(() => {
    const payload = dashboardQuery.data;
    if (!payload?.proposals?.length) return;

    const supplierData = {};
    const recommended = {};

    for (let partId = 1; partId <= 5; partId++) {
      const propData = payload.proposals[partId - 1];
      if (!propData?.proposals) continue;
      supplierData[partId] = propData.proposals.map((supplier) => ({
        ...supplier,
        part_id: partId,
      }));

      const recommendedRow = payload.optimize.recommended_selection?.find((row) => Number(row.part_id) === partId);
      if (recommendedRow) {
        recommended[partId] = recommendedRow.supplier_name;
      }
    }

    setData(supplierData);
    setAiChoice(recommended);
    setUserSelection(recommended);
    setEvaluation(payload.optimize);
    setAiEvaluation(payload.optimize);
  }, [dashboardQuery.data]);

  const dashboardPartIds = useMemo(
    () => Object.keys(data).map(Number).sort((a, b) => a - b),
    [data],
  );
  const scoutPartLabelsById = useMemo(() => {
    const labels = {};
    for (const partId of Object.keys(data).map(Number)) {
      labels[partId] = data[partId]?.[0]?.part_name || `Part ${partId}`;
    }
    return labels;
  }, [data]);
  const dashboardCandidatesFlat = useMemo(() => Object.values(data).flat().slice(0, 25), [data]);
  // Precache reads the latest selection without resubscribing on every click.
  const guideTargetRef = useRef({ candidatesByPart: data, userSelection });
  guideTargetRef.current = { candidatesByPart: data, userSelection };
  const guideChainKey = guideLocalCacheKey(buildGuideChain(data, userSelection));

  useEffect(() => {
    if (!dashboardQuery.isSuccess || dashboardPartIds.length === 0) return;
    const controller = new AbortController();
    runSupplyChainIdlePrecache({
      queryClient,
      partIds: dashboardPartIds,
      flatCandidates: dashboardCandidatesFlat,
      signal: controller.signal,
      getExtraBusy: () => userBackendBusyRef.current,
      getGuideTarget: () => guideTargetRef.current,
    }).catch(() => {});
    return () => controller.abort();
  }, [
    queryClient,
    dashboardQuery.isSuccess,
    dashboardQuery.dataUpdatedAt,
    dashboardPartIds,
    dashboardCandidatesFlat,
    userBackendBusyRef,
  ]);

  useEffect(() => {
    if (!guideChainKey) return undefined;
    const controller = new AbortController();
    prefetchGuideLocalForSelection({
      queryClient,
      candidatesByPart: guideTargetRef.current.candidatesByPart,
      userSelection: guideTargetRef.current.userSelection,
      signal: controller.signal,
      getExtraBusy: () => userBackendBusyRef.current,
    }).catch(() => {});
    return () => controller.abort();
  }, [queryClient, guideChainKey, userBackendBusyRef]);

  const runEvaluation = async (selection) => {
    setIsEvaluating(true);
    try {
      const currentChain = Object.keys(data).map((partId) => {
        const selectedName = selection[partId];
        return data[partId]?.find((supplier) => supplier.supplier_name === selectedName);
      }).filter(Boolean);
      const selectionKey = Object.keys(selection)
        .map(Number)
        .sort((a, b) => a - b)
        .map((partId) => `${partId}:${selection[partId]}`)
        .join('|');

      const result = await queryClient.fetchQuery({
        queryKey: ['evaluate', selectionKey],
        staleTime: 5 * 60 * 1000,
        queryFn: async () => {
          const res = await fetch(`${API_V1_BASE}/evaluate`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(currentChain),
          });
          return res.json();
        },
      });
      setEvaluation(result);
    } catch (err) {
      console.error('Evaluation failed:', err);
    } finally {
      setIsEvaluating(false);
    }
  };

  return {
    data,
    aiChoice,
    userSelection,
    setUserSelection,
    evaluation,
    aiEvaluation,
    isEvaluating,
    isLoading,
    dashboardPartIds,
    scoutPartLabelsById,
    runEvaluation,
    dashboardQuery,
  };
}
