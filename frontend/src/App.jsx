import React, { useState, useEffect, useRef, useMemo } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { 
  RefreshCcw, ShieldCheck, ChevronDown, ChevronRight, LayoutDashboard, 
  Settings, Activity, Binary, Route, Navigation, SlidersHorizontal,
  Lightbulb, Compass
} from 'lucide-react';
import jsyaml from 'js-yaml';

import ModelInsightsView from './components/ModelInsightsView';
import DecisionLogicView from './components/DecisionLogicView';
import ChoiceGuideView from './components/ChoiceGuideView';
import SystemGuideView from './components/SystemGuideView';
import SettingsView from './components/SettingsView';
import LocalizationView from './components/LocalizationView';
import ChainEditorDrawer from './components/ChainEditorDrawer';
import { GuideState } from './components/guide/GuideChrome';
import { API_V1_BASE } from './lib/apiConfig';
import { buildGuideChain, fetchDashboard, fetchSettingsPayload, guideLocalCacheKey, invalidateSupplyChainCaches } from './lib/backendApi';
import { prefetchGuideLocalForSelection, runSupplyChainIdlePrecache } from './lib/supplyChainIdlePrecache';

const API_BASE = API_V1_BASE;

const DataRow = ({ label, value, highlight = false, expertOnly = false }) => (
  <div className={`flex justify-between items-center border-b border-white/5 py-1 last:border-0 ${expertOnly ? 'bg-blue-500/5 px-1 rounded my-0.5' : ''}`}>
    <span className="text-[9px] text-slate-500 uppercase font-bold tracking-tight">
      {label}
    </span>
    <span className={`text-[11px] font-mono font-medium ${highlight ? 'text-red-400' : 'text-slate-300'}`}>
      {value}
    </span>
  </div>
);

const App = () => {
  const queryClient = useQueryClient();
  const [activeTab, setActiveTab] = useState('dashboard');
  const [isExpertMode, setIsExpertMode] = useState(true);
  const [isSidebarExpanded, setIsSidebarExpanded] = useState(false);
  const [expandedSuppliers, setExpandedSuppliers] = useState([]);
  
  const [data, setData] = useState({}); 
  const [aiChoice, setAiChoice] = useState({}); 
  const [userSelection, setUserSelection] = useState({}); 
  const [evaluation, setEvaluation] = useState(null);
  const [aiEvaluation, setAiEvaluation] = useState(null);
  const [isEvaluating, setIsEvaluating] = useState(false);
  const [isGenerating, setIsGenerating] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [orderQuantity, setOrderQuantity] = useState(1000);
  const [isSaving, setIsSaving] = useState(false);
  const [showSuccess, setShowSuccess] = useState(false);
  const [isTraining, setIsTraining] = useState(false);
  const [trainingProgress, setTrainingProgress] = useState(0);
  const [generationProgress, setGenerationProgress] = useState(0);
  const [complianceYaml, setComplianceYaml] = useState('{}'); 
  const [isValidYaml, setIsValidYaml] = useState(true);
  // Ref statt nur State — beim Save kann React einen Tick hinterherhinken
  const complianceYamlRef = useRef(complianceYaml);
  const [config, setConfig] = useState(null);
  const [settings, setSettings] = useState(null);
  
  const [coords, setCoords] = useState({});
  const [localizationSelection, setLocalizationSelection] = useState(null);
  const [showCardFieldFilters, setShowCardFieldFilters] = useState(false);
  const [chainEditorOpen, setChainEditorOpen] = useState(false);
  const [drawerExpandedSuppliers, setDrawerExpandedSuppliers] = useState([]);
  const [visibleCardFields, setVisibleCardFields] = useState([
    'reliability',
    'lead_time_days',
    'country_risk',
    'co2_per_unit',
    'discount',
    'norm_system',
    'tech_stack'
  ]);
  const cardRefs = useRef({});
  // SVG-Pfade brauchen Koordinaten relativ zu diesem Container, nicht zum offsetParent
  const dashboardPathsRootRef = useRef(null);
  const progressPollingRef = useRef({ training: null, generation: null });
  const userBackendBusyRef = useRef(false);

  const dashboardQuery = useQuery({
    queryKey: ['dashboard'],
    queryFn: fetchDashboard,
    staleTime: 5 * 60 * 1000,
  });

  const settingsQuery = useQuery({
    queryKey: ['settings'],
    queryFn: fetchSettingsPayload,
    staleTime: Infinity,
  });

  const isLoading = dashboardQuery.isPending && !dashboardQuery.data;

  useEffect(() => {
    const payload = dashboardQuery.data;
    if (!payload?.proposals?.length) return;

    const supplierData = {};
    const recommended = {};

    for (let pId = 1; pId <= 5; pId++) {
      const propData = payload.proposals[pId - 1];
      if (!propData?.proposals) continue;
      supplierData[pId] = propData.proposals.map((supplier) => ({
        ...supplier,
        part_id: pId,
      }));

      const rec = payload.optimize.recommended_selection?.find((s) => Number(s.part_id) === pId);
      if (rec) {
        recommended[pId] = rec.supplier_name;
      }
    }

    setData(supplierData);
    setAiChoice(recommended);
    setUserSelection(recommended);
    setEvaluation(payload.optimize);
    setAiEvaluation(payload.optimize);
  }, [dashboardQuery.data]);

  useEffect(() => {
    const payload = settingsQuery.data;
    if (!payload) return;
    setSettings(payload.data);
    setComplianceYaml(payload.raw);
    complianceYamlRef.current = payload.raw;
    try {
      jsyaml.load(payload.raw);
      setIsValidYaml(true);
    } catch {
      setIsValidYaml(false);
    }
  }, [settingsQuery.data]);

  userBackendBusyRef.current =
    isEvaluating ||
    isGenerating ||
    isUploading ||
    isTraining ||
    isSaving;

  const dashboardPartIds = useMemo(
    () => Object.keys(data).map(Number).sort((a, b) => a - b),
    [data],
  );
  const scoutPartLabelsById = useMemo(() => {
    const m = {};
    for (const pId of Object.keys(data).map(Number)) {
      m[pId] = data[pId]?.[0]?.part_name || `Part ${pId}`;
    }
    return m;
  }, [data]);
  const dashboardCandidatesFlat = useMemo(() => Object.values(data).flat().slice(0, 25), [data]);
  const guideTargetRef = useRef({ candidatesByPart: data, userSelection });
  guideTargetRef.current = { candidatesByPart: data, userSelection };
  const guideChainKey = guideLocalCacheKey(buildGuideChain(data, userSelection));

  useEffect(() => {
    if (!dashboardQuery.isSuccess || dashboardPartIds.length === 0) return;
    const ac = new AbortController();
    runSupplyChainIdlePrecache({
      queryClient,
      partIds: dashboardPartIds,
      flatCandidates: dashboardCandidatesFlat,
      signal: ac.signal,
      getExtraBusy: () => userBackendBusyRef.current,
      getGuideTarget: () => guideTargetRef.current,
    }).catch(() => {});
    return () => ac.abort();
  }, [
    queryClient,
    dashboardQuery.isSuccess,
    dashboardQuery.dataUpdatedAt,
    dashboardPartIds,
    dashboardCandidatesFlat,
  ]);

  useEffect(() => {
    if (!guideChainKey) return undefined;
    const ac = new AbortController();
    prefetchGuideLocalForSelection({
      queryClient,
      candidatesByPart: guideTargetRef.current.candidatesByPart,
      userSelection: guideTargetRef.current.userSelection,
      signal: ac.signal,
      getExtraBusy: () => userBackendBusyRef.current,
    }).catch(() => {});
    return () => ac.abort();
  }, [queryClient, guideChainKey]);

  const stopProgressPolling = (kind) => {
    const timerId = progressPollingRef.current[kind];
    if (timerId) {
      window.clearInterval(timerId);
      progressPollingRef.current[kind] = null;
    }
  };

  const startProgressPolling = (operation, setProgress, kind) => {
    stopProgressPolling(kind);
    const poll = async () => {
      try {
        const res = await fetch(`${API_V1_BASE}/progress/${operation}`);
        if (!res.ok) return;
        const payload = await res.json();
        setProgress(Math.max(0, Math.min(100, Number(payload.progress) || 0)));
      } catch (err) {
        console.error(`Progress polling failed for ${operation}:`, err);
      }
    };

    poll();
    const timerId = window.setInterval(poll, 500);
    progressPollingRef.current[kind] = timerId;
  };

  const navItems = [
    { id: 'dashboard', label: 'Dashboard', icon: <LayoutDashboard size={20} />, minLevel: 'user' },
    { id: 'choice', label: 'Your choice', icon: <Lightbulb size={20} />, minLevel: 'user' },
    { id: 'system', label: 'How it decides', icon: <Compass size={20} />, minLevel: 'user' },
    { id: 'analytics', label: 'Model Insights', icon: <Activity size={20} />, minLevel: 'expert' },
    { id: 'logic', label: 'Decision Logic', icon: <Binary size={20} />, minLevel: 'expert' },
    { id: 'settings', label: 'Settings', icon: <Settings size={20} />, minLevel: 'user' },
  ];

  const visibleNavItems = navItems.filter(item => item.minLevel === 'user' || isExpertMode);

  const refreshDashboardAfterMutation = async () => {
    await invalidateSupplyChainCaches(queryClient);
  };

  const handleGenerateData = async () => {
    setIsGenerating(true);
    setGenerationProgress(0);
    startProgressPolling("generate_data", setGenerationProgress, "generation");
    try {
      const res = await fetch(`${API_BASE}/generate_data`, { method: 'POST' });
      const result = await res.json();
      if (result.status === "success") {
        setGenerationProgress(100);
        await refreshDashboardAfterMutation();
      }
    } catch (err) {
      console.error("DataGen failed:", err);
    } finally {
      stopProgressPolling("generation");
      setIsGenerating(false);
      window.setTimeout(() => setGenerationProgress(0), 400);
    }
  };

  const handleFileUpload = async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    const formData = new FormData();
    formData.append('file', file);
    setIsUploading(true);
    try {
      const res = await fetch(`${API_BASE}/upload_csv`, { method: 'POST', body: formData });
      const result = await res.json();
      if (result.status === "success") {
        await refreshDashboardAfterMutation();
      }
    } catch (err) {
      console.error("Upload failed:", err);
    } finally {
      setIsUploading(false);
    }
  };

  const handleReset = async () => {
    const res = await fetch(`${API_BASE}/settings/reset`, { method: 'POST' });
    const result = await res.json();

    queryClient.setQueryData(['settings'], { data: result.data, raw: result.raw });
    setSettings(result.data);
    setComplianceYaml(result.raw);
    complianceYamlRef.current = result.raw;
    setIsValidYaml(true);
  };

  const handleTrainModel = async () => {
    setIsTraining(true);
    setTrainingProgress(0);
    startProgressPolling("train", setTrainingProgress, "training");
    try {
      const res = await fetch(`${API_BASE}/train`, { method: 'POST' });
      const result = await res.json();
      if (result.status === "success") {
        setTrainingProgress(100);
        alert("Training erfolgreich abgeschlossen: " + result.message);
        await refreshDashboardAfterMutation();
      }
    } catch (err) {
      console.error("Training failed:", err);
      alert("Fehler beim Training.");
    } finally {
      stopProgressPolling("training");
      setIsTraining(false);
      window.setTimeout(() => setTrainingProgress(0), 400);
    }
  };

  const runEvaluation = async (selection) => {
    setIsEvaluating(true);
    try {
      const currentChain = Object.keys(data).map(pId => {
        const selectedName = selection[pId];
        return data[pId]?.find(s => s.supplier_name === selectedName);
      }).filter(Boolean); // Dashboard-Refetch kann kurz Lücken haben

      const res = await fetch(`${API_BASE}/evaluate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(currentChain)
      });
      
      const result = await res.json();
      setEvaluation(result);
    } catch (err) {
      console.error("Evaluation failed:", err);
    } finally {
      setIsEvaluating(false);
    }
  };

  const handleConfigChange = (newVal) => {
    complianceYamlRef.current = newVal;
    setComplianceYaml(newVal);
    try {
      jsyaml.load(newVal);
      setIsValidYaml(true);
    } catch (e) {
      setIsValidYaml(false);
    }
  };

  const handleSave = async ({ requiresRetraining = false } = {}) => {
    setIsSaving(true);
    try {
      const rawYaml = complianceYamlRef.current;
      let currentConfig;
      try {
        currentConfig = jsyaml.load(rawYaml);
      } catch (e) {
        throw new Error(`YAML is not valid: ${e.message ?? e}`);
      }
      // Wizard-Mengen haben Vorrang vor manuellem YAML-Edit
      currentConfig.inventory_settings.part_specific_quantities = settings.inventory_settings.part_specific_quantities;
      const updatedYaml = jsyaml.dump(currentConfig);
      
      const res = await fetch(`${API_BASE}/settings`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ raw_content: updatedYaml }),
      });

      if (!res.ok) throw new Error(await res.text());
      
      if (requiresRetraining) {
        await handleTrainModel();
      } else {
        await refreshDashboardAfterMutation();
      }

      await queryClient.invalidateQueries({ queryKey: ['settings'] });

      setShowSuccess(true);
    } catch (err) {
      console.error("Save Error:", err);
      alert("Speichern fehlgeschlagen: " + err.message);
    } finally {
      setIsSaving(false);
    }
  };

  const updateCoords = () => {
    const root = dashboardPathsRootRef.current;
    if (!root) return;
    const rootRect = root.getBoundingClientRect();
    const newCoords = {};
    Object.keys(cardRefs.current).forEach((key) => {
      const el = cardRefs.current[key];
      if (el) {
        const r = el.getBoundingClientRect();
        newCoords[key] = {
          x: r.left + r.width / 2 - rootRect.left,
          y: r.top + r.height / 2 - rootRect.top,
        };
      }
    });
    setCoords(newCoords);
  };

  useEffect(() => {
    // Sidebar/Card-Animation braucht ~450ms bevor getBoundingClientRect stimmt
    const timer = setTimeout(updateCoords, 450);
    window.addEventListener('resize', updateCoords);
    return () => {
      clearTimeout(timer);
      window.removeEventListener('resize', updateCoords);
    };
  }, [isLoading, data, userSelection, expandedSuppliers, isSidebarExpanded, activeTab]);

  useEffect(() => {
    return () => {
      stopProgressPolling("training");
      stopProgressPolling("generation");
    };
  }, []);

  useEffect(() => {
    // Localization ist kein eigener Tab mehr — altes activeTab aufräumen
    if (activeTab === 'localization') setActiveTab('dashboard');
  }, [activeTab]);

  useEffect(() => {
    if (activeTab !== 'choice' && activeTab !== 'logic') {
      setChainEditorOpen(false);
    }
  }, [activeTab]);

  const openChainEditor = () => setChainEditorOpen(true);
  const closeChainEditor = () => setChainEditorOpen(false);

  const handleDrawerSelectSupplier = (pId, supplierName) => {
    const next = { ...userSelection, [pId]: supplierName };
    setUserSelection(next);
    runEvaluation(next);
  };

  const renderPath = (selection, color, isDashed = false) => {
    const pIds = [1, 2, 3, 4, 5];
    let pathD = "";
    pIds.forEach((pId, index) => {
      if (index < pIds.length - 1) {
        const start = coords[`${pId}-${selection[pId]}`];
        const end = coords[`${pId + 1}-${selection[pId + 1]}`];
        if (start && end) pathD += ` M ${start.x} ${start.y} L ${end.x} ${end.y}`;
      }
    });
    return (
      <path
        d={pathD}
        stroke={color}
        strokeWidth="4.5"
        fill="none"
        strokeDasharray={isDashed ? '14 10' : '0'}
        strokeLinecap="round"
        strokeLinejoin="round"
        className="transition-all duration-700 opacity-60"
      />
    );
  };

  const cardFieldConfig = [
    { id: 'reliability', label: 'Reliability' },
    { id: 'lead_time_days', label: 'Lead Time' },
    { id: 'country_risk', label: 'Country Risk' },
    { id: 'co2_per_unit', label: 'CO2 / Unit' },
    { id: 'discount', label: 'Discount' },
    { id: 'norm_system', label: 'Norm System' },
    { id: 'tech_stack', label: 'Tech Stack' }
  ];

  const toggleCardField = (fieldId) => {
    setVisibleCardFields((prev) => {
      if (prev.includes(fieldId)) {
        if (prev.length === 1) return prev;
        return prev.filter((id) => id !== fieldId);
      }
      return [...prev, fieldId];
    });
  };

  const renderDashboardView = () => (
    <div className="animate-in fade-in duration-700">
      
      <div className="sticky top-0 z-40 overflow-visible pb-4 pt-0 -mt-6 bg-slate-950/80 backdrop-blur-md">
        <div className="relative mx-auto max-w-6xl px-1 sm:px-0">
        <div className="flex min-h-20 w-full items-center justify-between rounded-4xl border border-white/10 bg-slate-900/40 py-3 px-6 shadow-2xl ring-1 ring-white/5 sm:px-8">
          <div className="space-y-1">
            <h1 className="text-3xl font-black italic tracking-tighter uppercase leading-none text-white flex items-center gap-4">
              <Route size={20} className="text-blue-400" />
              Pathfinder 
              {isExpertMode && (
                <span className="text-blue-500 text-[9px] font-mono bg-blue-500/10 px-2 py-1 rounded border border-blue-500/20 tracking-widest uppercase not-italic">
                  EXPERT_MODE
                </span>
              )}
            </h1>
          </div>

          <div className="flex gap-8 items-center">
            <div className="text-right px-6 border-r border-white/5">
              <span className="text-[8px] font-bold text-slate-400 uppercase block mb-1 tracking-widest">
                Cost: User / AI
              </span>
              <div className="flex items-baseline gap-2">
                <span className={`text-2xl font-mono ${
                  evaluation?.calculator?.total_cost < aiEvaluation?.calculator?.total_cost 
                    ? 'text-emerald-400'
                    : evaluation?.calculator?.total_cost > aiEvaluation?.calculator?.total_cost 
                      ? 'text-amber-500'
                      : 'text-slate-400'
                }`}>
                  {evaluation?.calculator?.total_cost?.toLocaleString()} €
                </span>
                <span className="text-lg text-slate-400">/</span>
                <span className="text-lg font-mono text-slate-400">
                  {aiEvaluation?.calculator?.total_cost?.toLocaleString()}€
                </span>
              </div>
            </div>

            <div className="text-right">
              <span className="text-[8px] font-bold text-slate-400 uppercase block mb-1 tracking-widest">
                Stability: User / AI
              </span>
              <div className="flex items-baseline gap-2">
                <span className={`text-2xl font-mono ${
                  evaluation?.judge?.risk_score < aiEvaluation?.judge?.risk_score 
                    ? 'text-emerald-400'
                    : evaluation?.judge?.risk_score > aiEvaluation?.judge?.risk_score 
                      ? 'text-amber-500'
                      : 'text-slate-400'
                }`}>
                  {((1 - (evaluation?.judge?.risk_score || 0)) * 100).toFixed(1)}%
                </span>
                <span className="text-lg text-slate-400">/</span>
                <span className="text-lg font-mono text-slate-400">
                  {((1 - (aiEvaluation?.judge?.risk_score || 0)) * 100).toFixed(1)}%
                </span>
              </div>
            </div>

            <button 
              onClick={() => { setUserSelection(aiChoice); runEvaluation(aiChoice); }} 
              className="ml-4 p-4 bg-blue-600/10 border border-blue-500/20 hover:bg-blue-600 rounded-2xl transition-all active:scale-90 group shadow-lg"
            >
              <RefreshCcw size={20} className={`text-blue-400 group-hover:text-white ${isEvaluating ? 'animate-spin' : ''}`} />
            </button>
          </div>
        </div>

        <div className="pointer-events-auto absolute left-full top-1/2 z-40 ml-3 -translate-y-1/2">
          <button
            type="button"
            onClick={() => setShowCardFieldFilters((prev) => !prev)}
            className="inline-flex size-14 shrink-0 items-center justify-center rounded-2xl border border-white/10 bg-slate-950/50 text-slate-300 transition-all hover:text-white"
            aria-label="Toggle card field filters"
            title="Filter visible card fields"
            aria-expanded={showCardFieldFilters}
          >
            <SlidersHorizontal size={24} className="shrink-0 text-current" strokeWidth={2} aria-hidden />
          </button>

          {showCardFieldFilters && (
            <div className="absolute right-0 top-full z-50 mt-2 w-136 rounded-2xl border border-white/10 bg-slate-900/95 p-4 shadow-2xl backdrop-blur-md">
              <div className="mb-3 flex items-center">
                <div className="text-[10px] font-bold uppercase tracking-widest text-slate-400">
                  Card Fields ({visibleCardFields.length}/{cardFieldConfig.length})
                </div>
                <button
                  type="button"
                  onClick={() => setVisibleCardFields(cardFieldConfig.map((f) => f.id))}
                  className="ml-auto inline-flex min-h-[44px] items-center justify-center rounded-full border border-white/10 bg-slate-950/50 px-4 py-3 text-[10px] font-bold uppercase tracking-wide text-slate-300 transition-all hover:text-white"
                >
                  Reset
                </button>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {cardFieldConfig.map((field) => {
                  const isActive = visibleCardFields.includes(field.id);
                  return (
                    <button
                      key={field.id}
                      type="button"
                      onClick={() => toggleCardField(field.id)}
                      className={`rounded-full border px-3 py-1.5 text-[10px] font-bold uppercase tracking-wide transition-all ${
                        isActive
                          ? 'border-blue-500/40 bg-blue-600/20 text-blue-200'
                          : 'border-white/10 bg-slate-950/40 text-slate-500 hover:text-slate-300'
                      }`}
                    >
                      {field.label}
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>
        </div>
      </div>

      {isLoading ? (
        <GuideState label="Loading the dashboard." />
      ) : (
      <div ref={dashboardPathsRootRef} className="relative mt-8">
        <svg className="absolute inset-0 w-full h-full pointer-events-none z-0 overflow-visible">
          {renderPath(aiChoice, "#3b82f6", true)}
          {renderPath(userSelection, "#f59e0b")}
        </svg>

        <div className="relative z-10 flex w-full flex-col gap-y-5">
          {[1, 2, 3, 4, 5].map((pId) => (
            <div key={`part-row-${pId}`} className="flex flex-row items-center gap-x-4">
              <div className="flex w-[7.5rem] shrink-0 items-center justify-end self-center sm:w-36">
                <span className="text-right text-[10px] font-bold uppercase tracking-[0.2em] text-slate-600 leading-snug">
                  {data[pId]?.[0]?.part_name || `Part ${pId}`}
                </span>
              </div>
              <div className="grid min-w-0 flex-1 grid-cols-5 gap-x-2">
                {[0, 1, 2, 3, 4].map((slotIndex) => {
                  const s = data[pId]?.[slotIndex];
                  if (!s) return <div key={`empty-${pId}-${slotIndex}`} />;
                  const isAi = aiChoice[pId] === s.supplier_name;
                  const isUser = userSelection[pId] === s.supplier_name;
                  const refKey = `${pId}-${s.supplier_name}`;
                  const isExpanded = expandedSuppliers.includes(refKey);

                  return (
                    <div key={refKey} ref={(el) => { cardRefs.current[refKey] = el; }}
                      className={`relative rounded-[1.2rem] border-2 transition-all duration-500 flex flex-col self-start overflow-hidden backdrop-blur-md
                        ${isUser ? 'border-amber-500 bg-amber-500/[0.07] shadow-xl z-20 scale-[1.02]' : 'border-slate-800/60 bg-slate-900/30 hover:border-slate-700/80'}`}
                    >
                      <div onClick={() => { const n = { ...userSelection, [pId]: s.supplier_name }; setUserSelection(n); runEvaluation(n); }} className="grow cursor-pointer p-4">
                        {isAi && <div className="absolute top-4 right-5 text-blue-500/40"><ShieldCheck size={18} /></div>}
                        <div className={`mb-2 truncate text-sm font-black tracking-tight ${isUser ? 'text-amber-400' : 'text-slate-100'}`}>{s.supplier_name}</div>
                        <div className="font-mono text-[13px] text-slate-500">{s.price.toLocaleString()} €</div>
                      </div>
                      <div onClick={(e) => { e.stopPropagation(); setExpandedSuppliers((prev) => (prev.includes(refKey) ? prev.filter((id) => id !== refKey) : [...prev, refKey])); }} className="flex h-8 cursor-pointer items-center justify-center border-t border-white/3 hover:bg-white/5">
                        <ChevronDown size={18} className={`text-slate-600 transition-all duration-500 ${isExpanded ? 'rotate-180 text-blue-400' : ''}`} />
                      </div>
                      <div className={`overflow-hidden bg-black/20 px-4 transition-all duration-500 ease-in-out ${isExpanded ? 'max-h-125 border-t border-white/3 py-4' : 'max-h-0'}`}>
                        <div className="space-y-1">
                          {visibleCardFields.includes('reliability') && (
                            <DataRow label="Reliability" value={`${(s.reliability * 100).toFixed(0)}%`} />
                          )}
                          {visibleCardFields.includes('lead_time_days') && (
                            <DataRow label="Lead Time" value={`${s.lead_time_days} Days`} />
                          )}
                          {visibleCardFields.includes('country_risk') && (
                            <DataRow label="Country Risk" value={`${(s.country_risk * 100).toFixed(0)}%`} />
                          )}
                          {visibleCardFields.includes('co2_per_unit') && (
                            <DataRow label="CO2 / Unit" value={`${s.co2_per_unit || '1.2'} kg`} />
                          )}
                          {visibleCardFields.includes('discount') && (
                            <DataRow
                              label="Discount"
                              value={`${((s.discount_percent || 0) * 100).toFixed(0)} % (> ${s.discount_threshold || 5000})`}
                            />
                          )}
                          {visibleCardFields.includes('norm_system') && (
                            <DataRow label="Norm System" value={s.norm_system || 'ISO 9001'} expertOnly />
                          )}
                          {visibleCardFields.includes('tech_stack') && (
                            <DataRow label="Tech Stack" value={s.tech_stack || 'Legacy'} expertOnly />
                          )}
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              setLocalizationSelection({
                                supplier_name: s.supplier_name,
                                lat: s.lat,
                                lng: s.lng,
                                city: s.city,
                                country: s.country,
                                part_id: pId
                              });
                            }}
                            className="mt-3 flex w-full items-center justify-center gap-2 rounded-lg border border-blue-500/30 bg-blue-600/10 px-3 py-2 text-[10px] font-bold uppercase tracking-widest text-blue-300 transition-all hover:bg-blue-600/20 hover:text-white"
                          >
                            <Navigation size={12} />
                            Open Route
                          </button>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      </div>
      )}
    </div>
  );

  return (
    <div className="flex bg-slate-950 min-h-screen text-slate-200 font-sans selection:bg-blue-500/30">
      <aside className={`fixed left-0 top-0 h-full bg-slate-900/60 border-r border-white/5 backdrop-blur-2xl z-50 transition-all duration-300 flex flex-col ${isSidebarExpanded ? 'w-64' : 'w-20'}`}>
        <div className="p-6 flex items-center justify-between">
          {isSidebarExpanded && <span className="font-black italic text-xl tracking-tighter text-white">Pathfinder</span>}
          <button onClick={() => setIsSidebarExpanded(!isSidebarExpanded)} className="p-2 hover:bg-white/10 rounded-xl mx-auto transition-all">
            <ChevronDown size={20} className={`transform transition-transform duration-500 ${isSidebarExpanded ? 'rotate-90' : '-rotate-90'}`} />
          </button>
        </div>
        <nav className="grow mt-8 space-y-2 overflow-y-auto px-3">
          {visibleNavItems.map((item) => (
            <div key={item.id} onClick={() => setActiveTab(item.id)} title={item.label}
              className={`flex items-center p-4 rounded-2xl cursor-pointer transition-all group relative
                ${activeTab === item.id ? 'bg-blue-600/15 text-blue-400 border border-blue-500/20 shadow-lg shadow-blue-900/10' : 'hover:bg-white/5 text-slate-500 hover:text-slate-200'}`}
            >
              <div className="min-w-6 flex justify-center">{item.icon}</div>
              {isSidebarExpanded && <span className="ml-4 font-bold tracking-tight">{item.label}</span>}
            </div>
          ))}
        </nav>

        <div className="p-4 border-t border-white/5 bg-black/20">
            <div className={`flex items-center ${isSidebarExpanded ? 'justify-between px-2' : 'justify-center'}`}>
            {isSidebarExpanded && (
                <div className="flex flex-col">
                <span className="text-[9px] font-black text-blue-500 uppercase tracking-widest">Expert</span>
                </div>
            )}
            <label className="relative inline-flex items-center cursor-pointer">
                <input 
                type="checkbox" 
                className="sr-only peer" 
                checked={isExpertMode} 
                onChange={() => {
                  setIsExpertMode((prev) => {
                    const next = !prev;
                    if (!next && (activeTab === 'analytics' || activeTab === 'logic')) {
                      setActiveTab('choice');
                    }
                    return next;
                  });
                }} 
                />
                <div className={`
                ${isSidebarExpanded ? 'w-11 h-6' : 'w-8 h-4'} 
                bg-slate-800 rounded-full peer 
                peer-checked:after:translate-x-full 
                after:content-[''] after:absolute after:top-0.5 after:left-0.5 
                after:bg-slate-400 after:rounded-full 
                ${isSidebarExpanded ? 'after:h-5 after:w-5' : 'after:h-3 after:w-3'} 
                after:transition-all peer-checked:bg-blue-600 peer-checked:after:bg-white
                `}></div>
            </label>
            </div>
        </div>
      </aside>

      <main className={`grow transition-all duration-300 relative ${isSidebarExpanded ? 'ml-64' : 'ml-20'}`}>
        <div className="p-12 max-w-400 mx-auto">
          {activeTab === 'dashboard' && (
            localizationSelection ? (
              <LocalizationView
                selectedSupplier={localizationSelection}
                onClose={() => setLocalizationSelection(null)}
              />
            ) : (
              renderDashboardView()
            )
          )}
          {activeTab === 'choice' && (
            <ChoiceGuideView
              candidatesByPart={data}
              userSelection={userSelection}
            />
          )}
          {activeTab === 'system' && (
            <SystemGuideView partIds={dashboardPartIds} partLabels={scoutPartLabelsById} />
          )}
          {activeTab === 'analytics' && (
            <ModelInsightsView availablePartIds={dashboardPartIds} scoutPartLabels={scoutPartLabelsById} />
          )}
          {activeTab === 'logic' && (
            <DecisionLogicView
              judgeCandidates={data}
              userSelection={userSelection}
              aiChoice={aiChoice}
            />
          )}

          {(activeTab === 'choice' || activeTab === 'logic') && !chainEditorOpen && (
            <button
              type="button"
              onClick={openChainEditor}
              className={`fixed top-1/2 z-[80] flex h-16 w-8 -translate-y-1/2 items-center justify-center rounded-r-xl border border-l-0 border-white/10 bg-slate-900/90 text-slate-300 shadow-lg transition-colors hover:text-white ${isSidebarExpanded ? 'left-64' : 'left-20'}`}
              aria-label="Open supplier grid"
            >
              <ChevronRight size={18} aria-hidden />
            </button>
          )}

          {(activeTab === 'choice' || activeTab === 'logic') && (
            <ChainEditorDrawer
              open={chainEditorOpen}
              onClose={closeChainEditor}
              data={data}
              aiChoice={aiChoice}
              userSelection={userSelection}
              evaluation={evaluation}
              aiEvaluation={aiEvaluation}
              isEvaluating={isEvaluating}
              expandedSuppliers={drawerExpandedSuppliers}
              setExpandedSuppliers={setDrawerExpandedSuppliers}
              visibleCardFields={visibleCardFields}
              onSelectSupplier={handleDrawerSelectSupplier}
              onResetToAi={() => {
                setUserSelection(aiChoice);
                runEvaluation(aiChoice);
              }}
            />
          )}
          
          {activeTab === 'settings' && settings && (
            <SettingsView
              data={data}
              API_BASE={API_BASE} 
              settings={settings}
              setSettings={setSettings}
              isExpertMode={isExpertMode}
              isTraining={isTraining}
              trainingProgress={trainingProgress}
              handleTrainModel={handleTrainModel}
              isGenerating={isGenerating}
              generationProgress={generationProgress}
              handleGenerateData={handleGenerateData}
              isUploading={isUploading}
              handleFileUpload={handleFileUpload}
              isSaving={isSaving}
              showSuccess={showSuccess}
              complianceYaml={complianceYaml}
              setComplianceYaml={setComplianceYaml}
              handleConfigChange={handleConfigChange}
              isValidYaml={isValidYaml}
              handleSave={handleSave}
              handleReset={handleReset}
            />
          )}
        </div>
      </main>
    </div>
  );
};

export default App;