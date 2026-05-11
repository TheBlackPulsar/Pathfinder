// Scout-focused explanations: parallel cached POSTs (SHAP, explainlocal, anchors) keyed per supplier row.
import React, { useState, useEffect, useCallback, useMemo } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { 
  Binary, Zap, RefreshCcw, ChevronRight, Target, Network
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
        : 'bg-slate-900/50 border-slate-700 opacity-30 grayscale'}`}
  >
    <Handle type="target" position={Position.Left} className="opacity-0!" />
    <div className={`text-[18px] uppercase font-black mb-1 tracking-widest text-center ${data.isActive ? 'text-emerald-500' : 'text-slate-500'}`}>
      Outcome
    </div>
    <div className={`text-[18px] font-black font-mono text-center ${data.isActive ? 'text-white' : 'text-slate-500'}`}>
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

const DecisionLogicView = ({ judgeCandidates }) => {
  const queryClient = useQueryClient();
  const [selectedIdx, setSelectedIdx] = useState(null);
  const [sample, setSample] = useState(null);
  const [activeExplainTab, setActiveExplainTab] = useState('anchors');
  const [explainTarget, setExplainTarget] = useState(null);

  const allCandidates = judgeCandidates ? Object.values(judgeCandidates).flat().slice(0, 25) : [];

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
    setSelectedIdx(null);
    queryClient.removeQueries({ queryKey: ['sampleData', 'scout'] });
    try {
      const data = await queryClient.fetchQuery({
        queryKey: ['sampleData', 'scout'],
        queryFn: fetchSampleScout,
        staleTime: 2 * 60 * 1000,
      });
      setSample(data);
      fetchLogic({ part_id: 1, ...data }, 'scout', 1);
    } catch (err) {
      console.error(err);
    }
  };

  useEffect(() => {
    (async () => {
      try {
        const data = await queryClient.fetchQuery({
          queryKey: ['sampleData', 'scout'],
          queryFn: fetchSampleScout,
          staleTime: 2 * 60 * 1000,
        });
        setSample(data);
        setExplainTarget({
          body: { part_id: 1, ...data },
          modelType: 'scout',
          partId: 1,
        });
      } catch (err) {
        console.error(err);
      }
    })();
  }, [queryClient]);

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

        const cleanedText = node.text.replace('value:', '').replace(/[\[\]]/g, '').trim();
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
            <div className="space-y-2 max-h-125 overflow-y-auto pr-2 custom-scrollbar">
              {allCandidates.map((c, i) => (
                <button key={i} onClick={() => { setSelectedIdx(i); fetchLogic(c, 'scout', c.part_id || 1); }}
                  className={`w-full p-3.5 rounded-xl border text-left transition-all flex justify-between items-center group
                    ${selectedIdx === i ? 'bg-blue-600/20 border-blue-500/50 shadow-inner' : 'bg-slate-950/20 border-white/5 hover:border-white/10'}`}>
                  <div className={`text-[12px] font-mono font-bold truncate ${selectedIdx === i ? 'text-blue-400' : 'text-slate-300'}`}>
                    {c.supplier_name}
                  </div>
                  <ChevronRight size={12} className={selectedIdx === i ? 'text-blue-400' : 'text-slate-800'} />
                </button>
              ))}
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


              <div className="bg-slate-900/40 border border-white/5 p-5 rounded-[3rem] backdrop-blur-xl relative overflow-hidden shadow-2xl">
                <div className="flex justify-between items-start mb-3">
                  <h3 className="text-xs font-bold text-slate-400 flex items-center gap-3 uppercase tracking-widest"><Binary size={18} className="text-emerald-500" /> SHAP Waterfall Plot</h3>
                  <div className="text-right font-mono"><span className="text-[8px] text-slate-500 uppercase block tracking-widest">Model Base</span><span className="text-xl text-white font-black italic">{shap?.base_value != null ? Number(shap.base_value).toFixed(4) : '—'}</span></div>
                </div>
                <div className="space-y-2 relative py-2 min-h-32">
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
              </div>

              <div className="bg-slate-900/40 border border-white/5 p-4 rounded-[2.5rem] backdrop-blur-xl shadow-xl relative overflow-hidden min-h-150">
                <div className="flex items-center justify-between mb-6">
                  <div className="flex items-center gap-3">
                    <Network size={18} className="text-blue-400" />
                    <span className="text-[10px] font-black uppercase text-slate-400 tracking-widest leading-none">Local Explanations</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      onClick={() => setActiveExplainTab('anchors')}
                      className={`px-3 py-1.5 rounded-full border text-[10px] font-black uppercase tracking-widest transition-all ${
                        activeExplainTab === 'anchors'
                          ? 'border-blue-500/40 bg-blue-600/20 text-blue-200'
                          : 'border-white/10 bg-slate-950/40 text-slate-500 hover:text-slate-300'
                      }`}
                    >
                      Anchors
                    </button>
                    <button
                      onClick={() => setActiveExplainTab('tree')}
                      className={`px-3 py-1.5 rounded-full border text-[10px] font-black uppercase tracking-widest transition-all ${
                        activeExplainTab === 'tree'
                          ? 'border-blue-500/40 bg-blue-600/20 text-blue-200'
                          : 'border-white/10 bg-slate-950/40 text-slate-500 hover:text-slate-300'
                      }`}
                    >
                      Decision Tree
                    </button>
                  </div>
                </div>

                {activeExplainTab === 'anchors' ? (
                  anchorsQuery.isPending && !anchors ? (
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
                        <div className={`text-sm font-black mt-1 ${
                          anchors?.prediction === 'Approved' 
                            ? 'text-green-400' 
                            : anchors?.prediction === 'Rejected' 
                              ? 'text-red-400' 
                              : 'text-white'
                        }`}>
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
                          const conditionMap = {
                            '<=': 'less or equal',
                            '>=': 'greater or equal',
                            '>': 'greater',
                            '<': 'lesser',
                            '==': 'equal'
                          };

                          const readableCondition = conditionMap[rule.condition] || rule.condition;

                          return (
                            <div key={`${rule.feature}-${idx}`} className="rounded-xl border border-white/10 bg-slate-950/40 p-3">
                              <div className="text-[9px] uppercase tracking-widest text-slate-500 font-bold mb-1">
                                Rule {idx + 1} - Weight {typeof rule.importance === 'number' ? `${(rule.importance * 100).toFixed(1)}%` : '-'}
                              </div>
                              <div className="text-sm font-mono text-slate-200">
                                {rule.feature} <span className="text-indigo-400 italic font-sans">{readableCondition}</span>
                              </div>
                            </div>
                          );
                        })
                      )}
                    </div>
                  </div>
                  )
                ) : localExplainQuery.isPending && !localExplainQuery.data ? (
                  <PanelSpinner label="Loading Decision Tree…" />
                ) : localExplainQuery.isError ? (
                  <div className="py-16 text-center text-sm text-red-400 font-mono">
                    Decision tree request failed: {localExplainQuery.error?.message ?? 'unknown error'}
                  </div>
                ) : localExplainQuery.data?.error ? (
                  <div className="py-16 text-center text-sm text-amber-400 font-mono">{localExplainQuery.data.error}</div>
                ) : (
                  <div className="h-150 w-full">
                    <ReactFlow
                      nodes={flowNodes}
                      edges={flowEdges}
                      nodeTypes={nodeTypes}
                      style={{ backgroundColor: 'transparent' }}
                      fitView
                      fitViewOptions={{ 
                        padding: 0.25,
                        includeHiddenNodes: false
                      }}
                      nodesDraggable={false}
                      panOnDrag={false}
                      zoomOnScroll={false}
                      zoomOnPinch={false}
                      colorMode="dark"
                      proOptions={{ hideAttribution: true }}
                    >
                      <Background 
                        color="#020617" 
                        gap={30} 
                        size={1} 
                        style={{ backgroundColor: '#070d1f' }}
                      />
                    </ReactFlow>
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

export default DecisionLogicView;