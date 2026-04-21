import React, { useState, useEffect, useCallback, useMemo } from 'react';
import { 
  Binary, Zap, RefreshCcw, ChevronRight, Target, Network
} from 'lucide-react';
import { ReactFlow, Background, Handle, Position, ConnectionLineType } from '@xyflow/react';
import '@xyflow/react/dist/style.css';


const API_BASE = "http://localhost:8000/api/v1";

// --- CUSTOM NODES ---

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
        : 'bg-slate-900/50 border-slate-700 opacity-30 grayscale'}`} // Verblasst & Graustufen wenn inaktiv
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

const DecisionLogicView = ({ judgeCandidates }) => {
  const [selectedIdx, setSelectedIdx] = useState(null);
  const [sample, setSample] = useState(null);
  const [shap, setShap] = useState(null);
  const [explainlocal, setexplainlocal] = useState(null);
  const [isLoading, setIsLoading] = useState(false);

  const allCandidates = judgeCandidates ? Object.values(judgeCandidates).flat().slice(0, 25) : [];

  // Whitelist Definition für Active Features
  const FEATURE_WHITELIST = [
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

const { flowNodes, flowEdges } = useMemo(() => {
  const nodes = [];
  const edges = [];
  const treeData = parseLogicTree(explainlocal?.logic_tree);
  
  // Extrahiere den aktiven Pfad aus den neuen Backend-Daten
  const activePathRules = explainlocal?.active_path || [];
  const fidelity = explainlocal?.fidelity_r2 || 0;

  const countLeaves = (node) => {
    if (node.children.length === 0) return 1;
    return node.children.reduce((acc, child) => acc + countLeaves(child), 0);
  };

  const ROOT_ID = 'manual-root';
  nodes.push({
    id: ROOT_ID,
    type: 'root',
    position: { x: 0, y: 0 },
    data: { text: `Fidelity: ${(fidelity * 100).toFixed(1)}%` }, // Zeige Fidelity an der Root
    draggable: false,
    selectable: false,
  });

  const NODE_SPACING = 120; 

const traverse = (children, parentId, level, yOffset, parentIsActive = false) => {
  // 1. Platzbedarf für dieses Level berechnen (basierend auf der Anzahl der Blätter)
  const totalLeavesInLevel = children.reduce((acc, child) => acc + countLeaves(child), 0);
  
  // Startpunkt für das vertikale Zentrieren der Gruppe
  let currentY = yOffset - (totalLeavesInLevel * NODE_SPACING) / 2;

  children.forEach((node, index) => {
    const leavesCount = countLeaves(node);
    const currentPathId = `${parentId}-${level}-${index}`;
    const isOutcome = node.text.includes('value:');
    
    // --- LOGIK FÜR DIE AKTIVIERUNG (HIGHLIGHTING) ---
    // Prüfe, ob die Bedingung dieses Knotens im active_path des Backends steht
    const isConditionMet = activePathRules.some(rule => {
      const featureName = rule.split(' ')[0];
      // Normalisierung: Backend liefert ≤, Baum-Text oft <=
      const normalizedNodeText = node.text.replace('<=', '≤');
      return normalizedNodeText.includes(featureName) && 
             ((normalizedNodeText.includes('≤') && rule.includes('≤')) || 
              (normalizedNodeText.includes('>') && rule.includes('>')));
    });

    // Ein Knoten ist aktiv, wenn:
    // a) Es die Wurzel ist (Initialer Start)
    // b) Er ein Split ist, der zutrifft UND der Pfad dorthin aktiv war
    // c) Er ein Outcome ist UND der Pfad dorthin aktiv war
    let isActive = false;
    if (parentId === ROOT_ID) {
      isActive = isConditionMet;
    } else if (isOutcome) {
      isActive = parentIsActive; 
    } else {
      isActive = parentIsActive && isConditionMet;
    }

    // --- POSITIONIERUNG ---
    const nodeY = currentY + (leavesCount * NODE_SPACING) / 2;

    // --- KNOTEN HINZUFÜGEN ---
    nodes.push({
      id: currentPathId,
      type: isOutcome ? 'outcome' : 'condition',
      position: { x: (level + 1) * 350, y: nodeY },
      data: { 
        text: node.text.replace('value:', '').replace(/[[]]/g, ''),
        isActive: isActive // Reiche Status an die Custom Nodes (RootNode, ConditionNode, OutcomeNode) weiter
      },
      draggable: false,
      selectable: false,
    });

    // --- KANTE HINZUFÜGEN ---
    edges.push({
      id: `e-${parentId}-${currentPathId}`,
      source: parentId,
      target: currentPathId,
      type: ConnectionLineType.SmoothStep,
      animated: isActive, // Nur der aktive Pfad "fließt"
      style: { 
        // Aktive Pfade: Blau (Split) oder Grün (Outcome). Inaktive Pfade: Dunkles Schiefergrau
        stroke: isActive ? (isOutcome ? '#10b981' : '#3b82f6') : '#1e293b', 
        strokeWidth: isActive ? 4 : 1.5,
        opacity: isActive ? 1 : 0.2, // Nicht erreichte Pfade verblassen stark
      },
    });

    // --- REKURSION ---
    if (node.children.length > 0) {
      traverse(node.children, currentPathId, level + 1, nodeY, isActive);
    }

    // Y-Offset für das nächste Geschwisterkind vorschieben
    currentY += leavesCount * NODE_SPACING;
  });
};

  if (treeData.length > 0) {
    traverse(treeData, ROOT_ID, 0, 0, true);
  }

  return { flowNodes: nodes, flowEdges: edges };
}, [explainlocal]);

  const fetchLogic = useCallback(async (inputData, targetLevel, partId = 1) => {
    setIsLoading(true);
    try {
      setSample(inputData);
      const queryPath = `?model_type=${targetLevel}&part_id=${partId}`;
      const [shapRes, anchorRes] = await Promise.all([
        fetch(`${API_BASE}/shap_values${queryPath}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(inputData) }),
        fetch(`${API_BASE}/explainlocal${queryPath}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(inputData) })
      ]);
      setShap(await shapRes.json());
      setexplainlocal(await anchorRes.json());
    } catch (err) { console.error(err); } finally { setIsLoading(false); }
  }, []);

  const handleRandomScout = async () => {
    setSelectedIdx(null);
    setIsLoading(true);
    try {
      const res = await fetch(`${API_BASE}/sample_data?model_type=scout`);
      const data = await res.json();
      fetchLogic({ part_id: 1, ...data }, 'scout', 1);
    } catch (err) { setIsLoading(false); }
  };

  useEffect(() => { handleRandomScout(); }, []);

  return (
    <div className="animate-in fade-in slide-in-from-bottom-8 duration-1000">
      
      {/* HEADER */}
      <div className="sticky top-0 z-40 pb-4 pt-0 -mt-6 bg-slate-950/80 backdrop-blur-md">
        <div className="flex justify-between items-center bg-slate-900/40 py-3 px-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 max-w-6xl mx-auto min-h-20">
          <h1 className="text-3xl font-black italic tracking-tighter uppercase leading-none text-white flex items-center gap-4">
            <Binary size={20} className="text-blue-400" />
            Decision Logic 
          </h1>
        </div>
      </div>
      
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-8 mt-8">
        {/* SIDEBAR */}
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

        {/* MAIN CONTENT */}
        <div className="lg:col-span-3 space-y-8">
          {isLoading ? (
            <div className="h-[70vh] flex flex-col items-center justify-center bg-slate-900/20 rounded-[3rem] border border-white/5 border-dashed">
              <RefreshCcw className="animate-spin text-blue-500 mb-6" size={40} />
              <p className="font-mono text-[10px] text-slate-500 tracking-[0.5em] uppercase">Calculating Graph...</p>
            </div>
          ) : (
            <>
              {/* FEATURE TILE */}
              <div className="bg-slate-900/40 border border-white/5 p-8 rounded-[2.5rem] backdrop-blur-xl shadow-xl">
                <h3 className="text-[10px] font-black text-slate-500 uppercase tracking-widest mb-6 flex items-center gap-2"><Target size={14} className="text-blue-500" /> Input Features</h3>
                <div className="grid grid-cols-4 gap-x-6 gap-y-2">
                  {sample && Object.entries(sample)
                    .filter(([k]) => FEATURE_WHITELIST.includes(k))
                    .sort(([a], [b]) => (a === 'part_name' ? -1 : b === 'part_name' ? 1 : 0))
                    .map(([k, v]) => {
                      // Falls das Feld die ID ist, nichts rendern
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


              {/* IMPACT SCORE */}
              <div className="bg-slate-900/40 border border-white/5 p-10 rounded-[3rem] backdrop-blur-xl relative overflow-hidden shadow-2xl">
                <div className="flex justify-between items-start mb-12">
                  <h3 className="text-xs font-bold text-slate-400 flex items-center gap-3 uppercase tracking-widest"><Binary size={18} className="text-emerald-500" /> SHAP Waterfall Plot</h3>
                  <div className="text-right font-mono"><span className="text-[8px] text-slate-500 uppercase block tracking-widest">Model Base</span><span className="text-xl text-white font-black italic">{shap?.base_value.toFixed(4)}</span></div>
                </div>
                <div className="space-y-4 relative py-4">
                  <div className="absolute left-1/2 top-0 bottom-0 w-px bg-white/10 border-l border-dashed z-0" />
                  {shap?.feature_names.map((name, i) => {
                    const val = shap.shap_values[i];
                    const isPos = val > 0;
                    const maxAbsVal = Math.max(...shap.shap_values.map(Math.abs), 0.1);
                    const widthPercent = (Math.abs(val) / maxAbsVal) * 35; 
                    return (
                      <div key={name} className="relative flex items-center w-full h-10 z-10">
                        {!isPos && <div className="absolute left-0 w-[42%] text-left text-[10px] font-mono uppercase text-emerald-500/80">{name.replace(/_/g, ' ')}</div>}
                        <div className={`absolute h-5 rounded-sm ${isPos ? 'bg-amber-500 shadow-[0_0_10px_rgba(245,158,11,0.2)]' : 'bg-emerald-500 shadow-[0_0_10px_rgba(16,185,129,0.2)]'}`} style={{ width: `${widthPercent}%`, left: isPos ? '50%' : 'auto', right: !isPos ? '50%' : 'auto' }}>
                          <span className={`absolute text-[9px] font-black font-mono ${isPos ? 'left-full ml-3 text-amber-400' : 'right-full mr-3 text-emerald-400'}`}>{isPos ? '+' : ''}{val.toFixed(4)}</span>
                        </div>
                        {isPos && <div className="absolute right-0 w-[42%] text-right text-[10px] font-mono uppercase text-amber-500/80">{name.replace(/_/g, ' ')}</div>}
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* TREE SECTION */}
              <div className="bg-slate-900/60 border border-white/10 rounded-[3rem] shadow-2xl overflow-hidden relative min-h-150">
                <div className="absolute top-8 left-10 z-10 flex items-center gap-3">
                   <Network size={20} className="text-blue-400" />
                   <span className="text-[10px] font-black uppercase text-slate-400 tracking-widest leading-none">Decision Tree</span>
                </div>
                
                <div className="h-150 w-full">
                  <ReactFlow
                    nodes={flowNodes}
                    edges={flowEdges}
                    nodeTypes={nodeTypes}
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
                    <Background color="#020617" gap={30} size={1} />
                  </ReactFlow>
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