// Scout-focused explanations: parallel cached POSTs (SHAP, explainlocal, anchors) keyed per supplier row.
import React, { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { 
  Binary, Zap, RefreshCcw, ChevronRight, ChevronDown, Target, Network, ShieldCheck
} from 'lucide-react';
import { ReactFlow, Background, Handle, Position, ConnectionLineType } from '@xyflow/react';
import '@xyflow/react/dist/style.css';

import {
  fetchExplainAnchors,
  fetchExplainLocal,
  fetchExplainShap,
  fetchSampleScout,
  explainBundleCacheKey,
} from '../lib/backendApi';

function PanelSpinner({ label }) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 py-14 text-slate-500">
      <RefreshCcw className="animate-spin text-blue-500" size={28} />
      <span className="font-mono text-[10px] uppercase tracking-widest">{label}</span>
    </div>
  );
}

const RootNode = ({ data }) => (
  <div style={{ width: '280px', minHeight: '90px' }} className="flex flex-col justify-center px-6 bg-blue-600/20 border-2 border-blue-500/50 rounded-2xl shadow-[0_0_20px_rgba(59,130,246,0.15)] backdrop-blur-md">
    <div className="text-[20px] text-blue-400 uppercase font-black mb-1 tracking-widest text-center">Root Entry</div>
    <div className="text-[18px] font-mono text-white font-bold text-center leading-tight">{data.text}</div>
    <Handle type="source" position={Position.Right} className="opacity-0!" />
  </div>
);

const ConditionNode = ({ data }) => (
  <div 
    style={{ width: '300px', minHeight: '80px' }} 
    className={`flex flex-col justify-center px-6 rounded-2xl shadow-xl backdrop-blur-md border transition-all duration-500
      ${data.isActive 
        ? 'bg-blue-600/30 border-blue-400 shadow-blue-500/40' 
        : 'bg-slate-900/90 border-purple-500/40 opacity-40'}`}
  >
    <Handle type="target" position={Position.Left} className="opacity-0!" />
    <div className={`text-[20px] uppercase font-black mb-1 tracking-widest text-center ${data.isActive ? 'text-blue-400' : 'text-purple-400'}`}>
        Branch Condition
    </div>
    <div className="text-[18px] font-mono text-slate-200 font-medium leading-snug text-center">{data.text}</div>
    <Handle type="source" position={Position.Right} className="opacity-0!" />
  </div>
);

const OutcomeNode = ({ data }) => (
  <div 
    style={{ width: '180px', minHeight: '80px' }} 
    className={`flex flex-col justify-center px-4 border-2 rounded-2xl transition-all duration-500
      ${data.isActive 
        ? 'bg-emerald-500/20 border-emerald-500 shadow-[0_0_20px_rgba(16,185,129,0.3)]' 
        : 'bg-slate-900/55 border-slate-600/35 shadow-inner'}`}
  >
    <Handle type="target" position={Position.Left} className="opacity-0!" />
    <div className={`text-[18px] uppercase font-black mb-1 tracking-widest text-center ${data.isActive ? 'text-emerald-500' : 'text-slate-500'}`}>
      Outcome
    </div>
    <div className={`text-[18px] font-black font-mono text-center ${data.isActive ? 'text-white' : 'text-slate-400'}`}>
      {data.text}
    </div>
  </div>
);

const nodeTypes = {
  root: RootNode,
  condition: ConditionNode,
  outcome: OutcomeNode,
};

/** Parse sklearn export_text condition lines, e.g. `reliability <= 0.40` / `discount_percent >  0.09`. */
function parseConditionLabel(text) {
  const t = text.trim().replace(/\s+/g, ' ');
  const le = t.match(/^([\w_]+)\s*<=\s*([\d.eE+-]+)/);
  if (le) return { feature: le[1], op: '<=', threshold: Number(le[2]) };
  const gt = t.match(/^([\w_]+)\s*>\s*([\d.eE+-]+)/);
  if (gt) return { feature: gt[1], op: '>', threshold: Number(gt[2]) };
  return null;
}

function thresholdNear(a, b, eps = 0.025) {
  return Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= eps;
}

const ANCHOR_OP_READABLE = {
  '<=': 'is less than or equal to',
  '>=': 'is greater than or equal to',
  '>': 'is greater than',
  '<': 'is less than',
  '==': 'equals',
};

function parseAnchorCondition(condition) {
  if (condition == null || typeof condition !== 'string') return null;
  const m = condition.trim().match(/^(<=|>=|==|>|<)\s*(.+)$/);
  if (!m) return { op: null, rest: condition.trim() };
  return { op: m[1], rest: m[2].trim() };
}

/** Readable anchor rule line: feature name and threshold/value bold; relational phrase normal weight. */
function AnchorReadableSentence({ feature, condition }) {
  const label = String(feature ?? '').replace(/_/g, ' ') || 'feature';
  const parsed = parseAnchorCondition(condition);

  if (!parsed) {
    const cond = condition != null ? String(condition).trim() : '';
    return (
      <>
        <strong className="font-bold text-slate-100">{label}</strong>
        {cond !== '' ? (
          <>
            {' '}
            <strong className="font-bold text-slate-100">{cond}</strong>
          </>
        ) : null}
      </>
    );
  }

  if (!parsed.op) {
    return (
      <>
        <strong className="font-bold text-slate-100">{label}</strong>{' '}
        <strong className="font-bold text-slate-100">{parsed.rest}</strong>
      </>
    );
  }

  const phrase = ANCHOR_OP_READABLE[parsed.op] ?? parsed.op;
  return (
    <>
      <strong className="font-bold text-slate-100">{label}</strong>{' '}
      <span className="font-normal text-slate-200">{phrase}</span>{' '}
      <strong className="font-bold text-slate-100">{parsed.rest}</strong>
    </>
  );
}

/** Match UI node to surrogate path: same feature+threshold as split, and <= vs > matches branch taken. */
function conditionOnActivePath(nodeText, splits) {
  if (!splits?.length) return null;
  const parsed = parseConditionLabel(nodeText);
  if (!parsed) return false;
  return splits.some(
    (s) =>
      s.feature === parsed.feature &&
      thresholdNear(s.threshold, parsed.threshold) &&
      ((parsed.op === '<=' && s.went_left) || (parsed.op === '>' && !s.went_left))
  );
}

function candidateRowKey(partId, supplierName) {
  return `${partId}::${supplierName}`;
}

const DecisionLogicView = ({ judgeCandidates, userSelection = {}, aiChoice = {} }) => {
  const queryClient = useQueryClient();
  const [selectedKey, setSelectedKey] = useState(null);
  const initialScoutAppliedRef = useRef(false);
  /** Bumped when the user picks a list candidate; stale random-scout fetches must not apply. */
  const randomScoutRequestGenRef = useRef(0);
  const diagnosticScrollRef = useRef(null);
  const [diagnosticScrollFade, setDiagnosticScrollFade] = useState({ top: false, bottom: false });
  const [sample, setSample] = useState(null);
  /** Single explanation panel: SHAP, Anchors, or Decision Tree (tabs). */
  const [explainView, setExplainView] = useState('shap');

  const explainTabs = useMemo(
    () => [
      { id: 'shap', label: 'SHAP waterfall', shortLabel: 'SHAP', Icon: Binary, accent: 'emerald' },
      { id: 'anchors', label: 'Anchors', shortLabel: 'Anchors', Icon: Network, accent: 'blue' },
      { id: 'tree', label: 'Decision tree', shortLabel: 'Tree', Icon: Binary, accent: 'blue' },
    ],
    []
  );
  const [explainTarget, setExplainTarget] = useState(null);

  /** Group suppliers by part (dashboard grid); cap total rows at 25 for parity with prior behavior. */
  const candidatesByPart = useMemo(() => {
    if (!judgeCandidates) return [];
    const partIds = Object.keys(judgeCandidates)
      .map(Number)
      .sort((a, b) => a - b);
    const MAX_TOTAL = 25;
    let remaining = MAX_TOTAL;
    const groups = [];
    for (const pId of partIds) {
      if (remaining <= 0) break;
      const rows = judgeCandidates[pId] || [];
      const chunk = rows.slice(0, remaining);
      remaining -= chunk.length;
      if (chunk.length === 0) continue;
      groups.push({
        partId: pId,
        partName: rows[0]?.part_name || `Part ${pId}`,
        suppliers: chunk,
      });
    }
    return groups;
  }, [judgeCandidates]);

  const updateDiagnosticScrollFade = useCallback(() => {
    const el = diagnosticScrollRef.current;
    if (!el) {
      setDiagnosticScrollFade({ top: false, bottom: false });
      return;
    }
    const { scrollTop, scrollHeight, clientHeight } = el;
    const epsilon = 8;
    const canScroll = scrollHeight > clientHeight + 2;
    setDiagnosticScrollFade({
      top: canScroll && scrollTop > epsilon,
      bottom: canScroll && scrollTop + clientHeight < scrollHeight - epsilon,
    });
  }, []);

  useEffect(() => {
    updateDiagnosticScrollFade();
  }, [candidatesByPart, updateDiagnosticScrollFade]);

  useEffect(() => {
    const el = diagnosticScrollRef.current;
    if (!el) return undefined;
    const ro = new ResizeObserver(() => updateDiagnosticScrollFade());
    ro.observe(el);
    return () => ro.disconnect();
  }, [updateDiagnosticScrollFade]);

  const FEATURE_WHITELIST = [
    // input-feature grid only (omit coords etc.)
    'part_name',
    'part_id', 
    'price', 
    'reliability', 
    'lead_time_days', 
    'country_risk', 
    'co2_per_unit', 
    'discount_threshold', 
    'discount_percent'
  ];

  const parseLogicTree = (lines) => {
    if (!lines || lines.length === 0) return [];
    const root = [];
    const stack = [{ level: -1, children: root }];
    lines.forEach(line => {
      const level = (line.match(/\|/g) || []).length;
      const cleanText = line.replace(/[|-]/g, '').trim();
      const node = { text: cleanText, children: [] };
      while (stack.length > 1 && stack[stack.length - 1].level >= level) stack.pop();
      stack[stack.length - 1].children.push(node);
      stack.push({ level, children: node.children });
    });
    return root;
  };

  const fetchLogic = useCallback((inputData, targetLevel, partId = 1) => {
    setSample(inputData);
    setExplainTarget({ body: inputData, modelType: targetLevel, partId });
  }, []);

  const handleRandomScout = async () => {
    const requestGen = ++randomScoutRequestGenRef.current;
    setSelectedKey(null);
    queryClient.removeQueries({ queryKey: ['sampleData', 'scout'] });
    try {
      const data = await queryClient.fetchQuery({
        queryKey: ['sampleData', 'scout'],
        queryFn: fetchSampleScout,
        staleTime: 2 * 60 * 1000,
      });
      if (requestGen !== randomScoutRequestGenRef.current) return;
      setSample(data);
      fetchLogic({ part_id: 1, ...data }, 'scout', 1);
    } catch (err) {
      console.error(err);
    }
  };

  useEffect(() => {
    if (initialScoutAppliedRef.current || explainTarget) return;
    const rows = judgeCandidates?.[1];
    const top = rows?.[0];
    if (!top) return;

    initialScoutAppliedRef.current = true;
    const pid = top.part_id ?? 1;
    setSelectedKey(candidateRowKey(pid, top.supplier_name));
    fetchLogic(top, 'scout', pid);
  }, [judgeCandidates, explainTarget, fetchLogic]);

  const explainBodyCacheKey = explainTarget
    ? explainBundleCacheKey(explainTarget.modelType, explainTarget.partId, explainTarget.body)
    : null;
  const explainQueriesEnabled = !!explainTarget?.body;

  const shapQuery = useQuery({
    queryKey: ['explain', 'shap', explainTarget?.modelType, explainTarget?.partId, explainBodyCacheKey],
    queryFn: () =>
      fetchExplainShap(explainTarget.body, explainTarget.modelType, explainTarget.partId),
    enabled: explainQueriesEnabled,
    staleTime: 15 * 60 * 1000,
  });

  const localExplainQuery = useQuery({
    queryKey: ['explain', 'local', explainTarget?.modelType, explainTarget?.partId, explainBodyCacheKey],
    queryFn: () =>
      fetchExplainLocal(explainTarget.body, explainTarget.modelType, explainTarget.partId),
    enabled: explainQueriesEnabled,
    staleTime: 15 * 60 * 1000,
  });

  const anchorsQuery = useQuery({
    queryKey: ['explain', 'anchors', explainTarget?.modelType, explainTarget?.partId, explainBodyCacheKey],
    queryFn: () =>
      fetchExplainAnchors(explainTarget.body, explainTarget.modelType, explainTarget.partId),
    enabled: explainQueriesEnabled,
    staleTime: 15 * 60 * 1000,
  });

  const shap = shapQuery.data;
  const anchors = anchorsQuery.data;

  const { flowNodes, flowEdges } = useMemo(() => {
    const nodes = [];
    const edges = [];
    const explainLocalData = localExplainQuery.data;
    const treeData = parseLogicTree(explainLocalData?.logic_tree);

    const activePathSplits = explainLocalData?.active_path_splits;
    const activePathRules = explainLocalData?.active_path || [];
    const fidelity = explainLocalData?.fidelity_r2 || 0;

    const countLeaves = (node) => {
      if (node.children.length === 0) return 1;
      return node.children.reduce((acc, child) => acc + countLeaves(child), 0);
    };

    const ROOT_ID = 'manual-root';
    nodes.push({
      id: ROOT_ID,
      type: 'root',
      position: { x: 0, y: 0 },
      data: { text: `Fidelity: ${(fidelity * 100).toFixed(1)}%` },
      draggable: false,
      selectable: false,
    });

    const NODE_SPACING = 120;

    const traverse = (children, parentId, level, yOffset, parentIsActive = false) => {
      const totalLeavesInLevel = children.reduce((acc, child) => acc + countLeaves(child), 0);

      let currentY = yOffset - (totalLeavesInLevel * NODE_SPACING) / 2;

      children.forEach((node, index) => {
        const leavesCount = countLeaves(node);
        const currentPathId = `${parentId}-${level}-${index}`;
        const isOutcome = node.text.includes('value:');

        const isConditionMet = activePathSplits?.length
          ? conditionOnActivePath(node.text, activePathSplits)
          : activePathRules.some((rule) => {
              const featureName = rule.split(' ')[0];
              const normalizedNodeText = node.text.replace('<=', '≤');
              return (
                normalizedNodeText.includes(featureName) &&
                ((normalizedNodeText.includes('≤') && rule.includes('≤')) ||
                  (normalizedNodeText.includes('>') && rule.includes('>')))
              );
            });

        let isActive = false;
        if (parentId === ROOT_ID) {
          isActive = isConditionMet;
        } else if (isOutcome) {
          isActive = parentIsActive;
        } else {
          isActive = parentIsActive && isConditionMet;
        }

        const nodeY = currentY + (leavesCount * NODE_SPACING) / 2;

        const cleanedText = node.text.replace('value:', '').replace(/\[/g, '').replace(/\]/g, '').trim();
        const parsedValue = Number(cleanedText);
        const outcomeText = Number.isFinite(parsedValue)
          ? `${(parsedValue * 100).toFixed(1)}%`
          : cleanedText;

        nodes.push({
          id: currentPathId,
          type: isOutcome ? 'outcome' : 'condition',
          position: { x: (level + 1) * 350, y: nodeY },
          data: {
            text: isOutcome ? outcomeText : cleanedText,
            isActive,
          },
          draggable: false,
          selectable: false,
        });

        edges.push({
          id: `e-${parentId}-${currentPathId}`,
          source: parentId,
          target: currentPathId,
          type: ConnectionLineType.SmoothStep,
          animated: isActive,
          style: {
            stroke: isActive ? (isOutcome ? '#10b981' : '#3b82f6') : '#1e293b',
            strokeWidth: isActive ? 4 : 1.5,
            opacity: isActive ? 1 : 0.2,
          },
        });

        if (node.children.length > 0) {
          traverse(node.children, currentPathId, level + 1, nodeY, isActive);
        }

        currentY += leavesCount * NODE_SPACING;
      });
    };

    if (treeData.length > 0) {
      traverse(treeData, ROOT_ID, 0, 0, true);
    }

    return { flowNodes: nodes, flowEdges: edges };
  }, [localExplainQuery.data]);

  const awaitingSample = !sample;

  return (
    <div className="animate-in fade-in slide-in-from-bottom-8 duration-1000">
      
      <div className="sticky top-0 z-40 pb-4 pt-0 -mt-6 bg-slate-950/80 backdrop-blur-md">
        <div className="flex justify-between items-center bg-slate-900/40 py-3 px-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 max-w-6xl mx-auto min-h-20">
          <h1 className="text-3xl font-black italic tracking-tighter uppercase leading-none text-white flex items-center gap-4">
            <Binary size={20} className="text-blue-400" />
            Decision Logic 
          </h1>
        </div>
      </div>
      
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-8 mt-8">
        <div className="lg:col-span-1 space-y-6">
          <div className="bg-slate-900/40 border border-white/5 rounded-[2.5rem] p-6 backdrop-blur-xl shadow-2xl">
            <h3 className="text-[10px] font-black text-slate-500 uppercase tracking-[0.3em] mb-6 px-2 text-center">Diagnostic Target</h3>
            <button onClick={handleRandomScout} className="w-full p-5 rounded-2xl border border-blue-500/30 bg-blue-500/10 hover:bg-blue-500/20 transition-all flex items-center gap-4 group mb-6">
              <Zap size={18} className="text-blue-400" />
              <div className="text-left font-black uppercase text-white tracking-widest text-[10px]">Random Scout</div>
            </button>
            <div className="relative">
              {diagnosticScrollFade.top && (
                <div
                  className="pointer-events-none absolute inset-x-0 top-0 z-2 h-9 rounded-t-xl bg-linear-to-b from-slate-950 from-40% via-slate-950/70 to-transparent"
                  aria-hidden
                />
              )}
              <div
                ref={diagnosticScrollRef}
                onScroll={updateDiagnosticScrollFade}
                className="max-h-[min(28rem,55vh)] overflow-y-auto overscroll-y-contain rounded-xl border border-white/4 bg-slate-950/30 py-1 pl-1 pr-0 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
              >
                {candidatesByPart.map((group) => (
                  <div key={group.partId} className="mb-3 last:mb-1">
                    <div className="sticky top-0 z-1 mb-2 flex items-center gap-2 border-b border-white/10 bg-slate-950/95 py-2 pl-2 pr-1 backdrop-blur-md">
                      <span className="h-px flex-1 bg-linear-to-r from-transparent via-blue-500/25 to-transparent" aria-hidden />
                      <span className="shrink-0 text-[9px] font-black uppercase tracking-[0.22em] text-slate-400">
                        {group.partName}
                      </span>
                      <span className="h-px flex-1 bg-linear-to-l from-transparent via-blue-500/25 to-transparent" aria-hidden />
                    </div>
                    <div className="space-y-2 px-1 pb-1">
                      {group.suppliers.map((c) => {
                        const pid = c.part_id ?? group.partId;
                        const partKey = Number(pid);
                        const rowKey = candidateRowKey(pid, c.supplier_name);
                        const isSel = selectedKey === rowKey;
                        const userPick = userSelection[partKey] ?? userSelection[pid];
                        const aiPick = aiChoice[partKey] ?? aiChoice[pid];
                        const isUserPick = userPick === c.supplier_name;
                        const isAiPick = aiPick === c.supplier_name;
                        return (
                          <button
                            key={rowKey}
                            type="button"
                            onClick={() => {
                              randomScoutRequestGenRef.current += 1;
                              setSelectedKey(rowKey);
                              fetchLogic(c, 'scout', pid);
                            }}
                            className={`group flex w-full items-center gap-2 rounded-xl border p-3.5 text-left transition-all
                              ${
                                isUserPick && isSel
                                  ? 'border-amber-500/60 bg-amber-500/20 shadow-inner'
                                  : isSel
                                    ? 'border-blue-500/50 bg-blue-600/20 shadow-inner'
                                    : isUserPick
                                      ? 'border-amber-500 bg-slate-950/20 hover:border-amber-500/90'
                                      : 'border-white/5 bg-slate-950/20 hover:border-white/10'
                              }`}
                          >
                            <div
                              className={`min-w-0 flex-1 truncate font-mono text-[12px] font-bold ${
                                isUserPick && isSel
                                  ? 'text-amber-400'
                                  : isSel
                                    ? 'text-blue-400'
                                    : 'text-slate-300'
                              }`}
                            >
                              {c.supplier_name}
                            </div>
                            <div className="flex shrink-0 items-center gap-1.5">
                              {isAiPick && (
                                <ShieldCheck
                                  size={16}
                                  className="text-blue-500/45"
                                  aria-label="AI recommended supplier"
                                />
                              )}
                              <ChevronRight
                                size={12}
                                className={
                                  isUserPick && isSel
                                    ? 'text-amber-400/90'
                                    : isSel
                                      ? 'text-blue-400'
                                      : 'text-slate-800'
                                }
                              />
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
              {diagnosticScrollFade.bottom && (
                <div
                  className="pointer-events-none absolute inset-x-0 bottom-0 z-2 h-14 rounded-b-xl bg-linear-to-t from-slate-950 from-35% via-slate-950/75 to-transparent"
                  aria-hidden
                />
              )}
              {diagnosticScrollFade.bottom && (
                <div
                  className="pointer-events-none absolute bottom-1.5 left-1/2 z-3 flex -translate-x-1/2 flex-col items-center gap-0.5 opacity-90"
                  aria-hidden
                >
                  <ChevronDown className="animate-pulse text-blue-500/55" size={15} strokeWidth={2.5} />
                  <span className="text-[6px] font-mono uppercase tracking-[0.35em] text-slate-500">Scroll</span>
                </div>
              )}
            </div>
          </div>
        </div>

        <div className="lg:col-span-3 space-y-8">
          {awaitingSample ? (
            <div className="h-[70vh] flex flex-col items-center justify-center bg-slate-900/20 rounded-[3rem] border border-white/5 border-dashed">
              <RefreshCcw className="animate-spin text-blue-500 mb-6" size={40} />
              <p className="font-mono text-[10px] text-slate-500 tracking-[0.5em] uppercase">Loading sample…</p>
            </div>
          ) : (
            <>
              <div className="bg-slate-900/40 border border-white/5 p-4 rounded-[2.5rem] backdrop-blur-xl shadow-xl">
                <h3 className="text-[10px] font-black text-slate-500 uppercase tracking-widest mb-4 flex items-center gap-2"><Target size={14} className="text-blue-500" /> Input Features</h3>
                <div className="grid grid-cols-4 gap-x-6 gap-y-2">
                  {sample && Object.entries(sample)
                    .filter(([k]) => FEATURE_WHITELIST.includes(k))
                    .sort(([a], [b]) => (a === 'part_name' ? -1 : b === 'part_name' ? 1 : 0))
                    .map(([k, v]) => {
                      if (k === 'part_id') return null;

                      return (
                        <div key={k} className="flex flex-col border-b border-white/5 pb-2">
                          <span className="text-[10px] uppercase font-bold tracking-tighter text-slate-600">
                            {k.replace(/_/g, ' ')}
                          </span>
                          <span className="text-xs font-mono text-slate-200">
                            {typeof v === 'number' ? v.toFixed(3) : v}
                          </span>
                        </div>
                      );
                    })}
                </div>
              </div>


              {/* Tabs sit inside the card; tab strip is flush with the box top (no gap above selectors) */}
              <div className="relative flex flex-col overflow-hidden rounded-[3rem] border border-white/10 bg-slate-900/40 shadow-2xl backdrop-blur-xl">
                <div
                  role="tablist"
                  aria-label="Explanation visualization"
                  className="relative z-40 flex flex-wrap items-start justify-between gap-x-3 gap-y-1 border-b border-white/6 bg-transparent pl-0 pr-3 pb-0 pt-0 sm:pr-5"
                >
                  <div className="flex min-w-0 flex-none items-end justify-start gap-0">
                    {explainTabs.map((tab, index) => {
                      const { id, label, shortLabel, Icon, accent } = tab;
                      const active = explainView === id;
                      const iconTint =
                        accent === 'emerald'
                          ? active
                            ? 'text-emerald-400'
                            : 'text-emerald-500/40 group-hover:text-emerald-400/85'
                          : active
                            ? 'text-blue-400'
                            : 'text-slate-500 group-hover:text-blue-400/85';
                      return (
                        <button
                          key={id}
                          type="button"
                          role="tab"
                          id={`explain-tab-${id}`}
                          title={label}
                          aria-label={label}
                          aria-selected={active}
                          tabIndex={active ? 0 : -1}
                          onClick={() => setExplainView(id)}
                          className={`group relative flex shrink-0 items-center justify-center gap-1.5 rounded-none border border-b-0 border-white/8 bg-transparent py-2 transition-[opacity,border-color,color] duration-200 sm:justify-start sm:gap-2 sm:py-2.5
                            ${index === 0 ? 'min-w-24 rounded-tl-[calc(3rem-1px)] border-l pl-6 pr-3 sm:min-w-24 sm:pl-9 sm:pr-4' : '-ml-px border-l-0 px-2.5 sm:px-4'}
                            ${active ? 'z-20 opacity-100 border-white/15' : 'z-10 opacity-80 hover:opacity-95'}
                            `}
                        >
                          <Icon size={14} className={`shrink-0 transition-colors ${iconTint}`} aria-hidden />
                          <span
                            className={`truncate text-[8px] font-bold uppercase tracking-[0.07em] sm:text-[10px] sm:tracking-[0.12em] ${
                              active ? 'text-slate-100' : 'text-slate-500 group-hover:text-slate-300'
                            }`}
                          >
                            {shortLabel}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                  {explainView === 'shap' && (
                    <div className="shrink-0 pt-0 pb-1 pr-0.5 text-right font-mono sm:pb-1.5">
                      <span className="text-[7px] text-slate-500 uppercase tracking-widest sm:text-[8px]">
                        Model base
                      </span>
                      <span className="block text-base leading-tight text-white font-black italic sm:text-lg">
                        {shap?.base_value != null ? Number(shap.base_value).toFixed(4) : '—'}
                      </span>
                    </div>
                  )}
                </div>

                <div
                  className="flex flex-col px-4 pb-5 pt-4 sm:px-5 sm:pb-6"
                  role="tabpanel"
                  aria-labelledby={`explain-tab-${explainView}`}
                >
                  {explainView === 'shap' && (
                    <div className="relative space-y-1 py-1">
                      {shapQuery.isPending && !shap ? (
                        <PanelSpinner label="Loading SHAP…" />
                      ) : shapQuery.isError ? (
                        <div className="py-8 text-center text-sm text-red-400 font-mono">
                          SHAP request failed: {shapQuery.error?.message ?? 'unknown error'}
                        </div>
                      ) : shap?.error ? (
                        <div className="py-8 text-center text-sm text-amber-400 font-mono">{shap.error}</div>
                      ) : (
                        <>
                          <div className="absolute left-1/2 top-0 bottom-0 w-px bg-white/10 border-l border-dashed z-0" />
                          {(shap?.feature_names ?? []).map((name, i) => {
                            const val = shap.shap_values[i];
                            const isPos = val > 0;
                            const maxAbsVal = Math.max(...shap.shap_values.map(Math.abs), 0.1);
                            const widthPercent = (Math.abs(val) / maxAbsVal) * 35;
                            return (
                              <div key={name} className="relative flex items-center w-full h-10 z-10">
                                {!isPos && (
                                  <div className="absolute left-0 w-[42%] text-left text-[10px] font-mono uppercase text-emerald-500/80">
                                    {name.replace(/_/g, ' ')}
                                  </div>
                                )}
                                <div
                                  className={`absolute h-5 rounded-sm ${isPos ? 'bg-amber-500 shadow-[0_0_10px_rgba(245,158,11,0.2)]' : 'bg-emerald-500 shadow-[0_0_10px_rgba(16,185,129,0.2)]'}`}
                                  style={{
                                    width: `${widthPercent}%`,
                                    left: isPos ? '50%' : 'auto',
                                    right: !isPos ? '50%' : 'auto',
                                  }}
                                >
                                  <span
                                    className={`absolute text-[9px] font-black font-mono ${isPos ? 'left-full ml-3 text-amber-400' : 'right-full mr-3 text-emerald-400'}`}
                                  >
                                    {isPos ? '+' : ''}
                                    {val.toFixed(4)}
                                  </span>
                                </div>
                                {isPos && (
                                  <div className="absolute right-0 w-[42%] text-right text-[10px] font-mono uppercase text-amber-500/80">
                                    {name.replace(/_/g, ' ')}
                                  </div>
                                )}
                              </div>
                            );
                          })}
                        </>
                      )}
                    </div>
                  )}

                  {explainView === 'anchors' &&
                    (anchorsQuery.isPending && !anchors ? (
                      <PanelSpinner label="Loading Anchors…" />
                    ) : anchorsQuery.isError ? (
                      <div className="py-12 text-center text-sm text-red-400 font-mono">
                        Anchors request failed: {anchorsQuery.error?.message ?? 'unknown error'}
                      </div>
                    ) : (
                      <div className="space-y-4">
                        <div className="grid grid-cols-3 gap-3">
                          <div className="rounded-xl border border-white/10 bg-slate-950/40 p-3">
                            <div className="text-[9px] uppercase tracking-widest text-slate-500 font-bold">Prediction</div>
                            <div
                              className={`text-sm font-black mt-1 ${
                                anchors?.prediction === 'Approved'
                                  ? 'text-green-400'
                                  : anchors?.prediction === 'Rejected'
                                    ? 'text-red-400'
                                    : 'text-white'
                              }`}
                            >
                              {anchors?.prediction ?? '-'}
                            </div>
                          </div>
                          <div className="rounded-xl border border-white/10 bg-slate-950/40 p-3">
                            <div className="text-[9px] uppercase tracking-widest text-slate-500 font-bold">Confidence</div>
                            <div className="text-sm font-black text-white mt-1">
                              {typeof anchors?.confidence === 'number' ? `${(anchors.confidence * 100).toFixed(1)}%` : '-'}
                            </div>
                          </div>
                          <div className="rounded-xl border border-white/10 bg-slate-950/40 p-3">
                            <div className="text-[9px] uppercase tracking-widest text-slate-500 font-bold">Coverage</div>
                            <div className="text-sm font-black text-white mt-1">
                              {typeof anchors?.coverage === 'number' ? `${(anchors.coverage * 100).toFixed(1)}%` : '-'}
                            </div>
                          </div>
                        </div>

                        <div className="space-y-2 max-h-104 overflow-y-auto pr-2 custom-scrollbar">
                          {(anchors?.anchors || []).length === 0 ? (
                            <div className="text-[11px] font-mono text-slate-500">No anchors available for this sample.</div>
                          ) : (
                            anchors.anchors.map((rule, idx) => {
                              return (
                                <div key={`${rule.feature}-${idx}`} className="rounded-xl border border-white/10 bg-slate-950/40 p-3">
                                  <div className="text-[9px] uppercase tracking-widest text-slate-500 font-bold mb-1">
                                    Rule {idx + 1} - Weight{' '}
                                    {typeof rule.importance === 'number' ? `${(rule.importance * 100).toFixed(1)}%` : '-'}
                                  </div>
                                  <div className="font-sans text-sm leading-snug text-slate-200">
                                    <AnchorReadableSentence feature={rule.feature} condition={rule.condition} />
                                  </div>
                                  {rule.rule && rule.rule !== `${rule.feature} ${rule.condition}`.trim() ? (
                                    <div className="text-[10px] font-mono text-slate-500 mt-1.5">{rule.rule}</div>
                                  ) : null}
                                </div>
                              );
                            })
                          )}
                        </div>
                      </div>
                    ))}

                  {explainView === 'tree' &&
                    (localExplainQuery.isPending && !localExplainQuery.data ? (
                      <PanelSpinner label="Loading Decision Tree…" />
                    ) : localExplainQuery.isError ? (
                      <div className="py-16 text-center text-sm text-red-400 font-mono">
                        Decision tree request failed: {localExplainQuery.error?.message ?? 'unknown error'}
                      </div>
                    ) : localExplainQuery.data?.error ? (
                      <div className="py-16 text-center text-sm text-amber-400 font-mono">{localExplainQuery.data.error}</div>
                    ) : (
                      <div className="h-150 w-full min-h-90">
                        <ReactFlow
                          nodes={flowNodes}
                          edges={flowEdges}
                          nodeTypes={nodeTypes}
                          style={{ backgroundColor: 'transparent' }}
                          fitView
                          fitViewOptions={{
                            padding: 0.25,
                            includeHiddenNodes: false,
                          }}
                          nodesDraggable={false}
                          panOnDrag={false}
                          zoomOnScroll={false}
                          zoomOnPinch={false}
                          colorMode="dark"
                          proOptions={{ hideAttribution: true }}
                        >
                          <Background color="#020617" gap={30} size={1} style={{ backgroundColor: '#070d1f' }} />
                        </ReactFlow>
                      </div>
                    ))}
                  </div>
                </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

export default DecisionLogicView;