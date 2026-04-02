import React, { useState, useEffect, useRef } from 'react';
import { 
  RefreshCcw, ShieldCheck, Loader2, ChevronDown, 
  LayoutDashboard, Settings, Activity, Binary, Zap,
  Package, Save, Check
} from 'lucide-react';

// IMPORT DER EXTERNEN KOMPONENTEN
import ModelInsightsView from './components/ModelInsightsView';
import DecisionLogicView from './components/DecisionLogicView';

const API_BASE = "http://localhost:8000/api/v1";

// --- Hilfskomponente für Datenzeilen ---
const DataRow = ({ label, value, highlight = false, expertOnly = false }) => (
  <div className={`flex justify-between items-center border-b border-white/5 pb-1.5 last:border-0 ${expertOnly ? 'bg-blue-500/5 px-1 rounded my-0.5' : ''}`}>
    <span className="text-[10px] text-slate-500 uppercase font-semibold tracking-tight">
      {label} {expertOnly && <span className="text-[8px] text-blue-400/60 ml-1 font-mono">[XAI]</span>}
    </span>
    <span className={`text-xs font-mono ${highlight ? 'text-red-400' : 'text-slate-300'}`}>{value}</span>
  </div>
);

const App = () => {
  // --- UI & Navigation States ---
  const [activeTab, setActiveTab] = useState('dashboard');
  const [isExpertMode, setIsExpertMode] = useState(true);
  const [isSidebarExpanded, setIsSidebarExpanded] = useState(false);
  const [expandedSuppliers, setExpandedSuppliers] = useState([]);
  
  // --- Data States ---
  const [data, setData] = useState({}); 
  const [aiChoice, setAiChoice] = useState({}); 
  const [userSelection, setUserSelection] = useState({}); 
  const [evaluation, setEvaluation] = useState(null);
  const [aiEvaluation, setAiEvaluation] = useState(null);
  const [isLoading, setIsLoading] = useState(true);
  const [isEvaluating, setIsEvaluating] = useState(false);
  const [isGenerating, setIsGenerating] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [orderQuantity, setOrderQuantity] = useState(1000);
  const [isSaving, setIsSaving] = useState(false);
  const [showSuccess, setShowSuccess] = useState(false);
  
  // --- Visual States (Paths) ---
  const [coords, setCoords] = useState({});
  const cardRefs = useRef({});

  // --- Navigation Configuration ---
  const navItems = [
    { id: 'dashboard', label: 'Dashboard', icon: <LayoutDashboard size={20} />, minLevel: 'user' },
    { id: 'analytics', label: 'Model Insights', icon: <Activity size={20} />, minLevel: 'expert' },
    { id: 'logic', label: 'Decision Logic', icon: <Binary size={20} />, minLevel: 'expert' },
    { id: 'settings', label: 'Settings', icon: <Settings size={20} />, minLevel: 'user' },
  ];

  const visibleNavItems = navItems.filter(item => item.minLevel === 'user' || isExpertMode);

  // --- Logik: Data Fetching ---
  const initDashboard = async () => {
    setIsLoading(true);
    try {
      // 1. Die KI-Optimierung für die gesamte Kette abfragen
      const optRes = await fetch(`${API_BASE}/optimize`, { method: 'POST' });
      const optData = await optRes.json();
      
      const recommended = {};
      const supplierData = {};
      
      // 2. Für jedes der 5 Bauteile die verfügbaren Lieferanten (Proposals) laden
      for (let pId = 1; pId <= 5; pId++) {
        const propRes = await fetch(`${API_BASE}/proposals/${pId}`);
        const propData = await propRes.json();
        
        // WICHTIG: Wir injizieren die pId in jedes Lieferanten-Objekt.
        // So weiß die 'DecisionLogicView' später ohne Nutzereingabe, 
        // welche Modell-ID sie für die XAI-Analyse (SHAP/Anchors) nutzen muss.
        supplierData[pId] = propData.proposals.map(supplier => ({
          ...supplier,
          part_id: pId 
        }));
        
        // Die Empfehlung der KI für dieses spezifische Bauteil extrahieren
        const rec = optData.recommended_selection.find(s => Number(s.part_id) === pId);
        if (rec) {
          recommended[pId] = rec.supplier_name;
        }
      }

      // 3. States synchronisieren
      setData(supplierData);          // Alle verfügbaren Optionen pro Part
      setAiChoice(recommended);       // Die "blaue" Ideallinie der KI
      setUserSelection(recommended);  // Die "gelbe" Linie des Nutzers (initial identisch)
      
      // Evaluation-Daten (Kosten, Risiko) für den Header speichern
      setEvaluation(optData);
      setAiEvaluation(optData);
      
    } catch (err) { 
      console.error("Init failed:", err); 
    } finally { 
      setIsLoading(false); 
    }
  };

    const handleGenerateData = async () => {
      setIsGenerating(true);
      try {
        const res = await fetch(`${API_BASE}/generate_data`, { method: 'POST' });
        const result = await res.json();
        if (result.status === "success") {
          // Nach der Generierung das Dashboard neu laden, um die neuen Daten zu sehen
          await initDashboard();
        }
      } catch (err) {
        console.error("DataGen failed:", err);
      } finally {
        setIsGenerating(false);
      }
    };

    const handleFileUpload = async (event) => {
    const file = event.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('file', file);

    setIsUploading(true);
    try {
      const res = await fetch(`${API_BASE}/upload_csv`, {
        method: 'POST',
        body: formData,
      });
      const result = await res.json();
      if (result.status === "success") {
        alert("CSV erfolgreich hochgeladen und lokal gespeichert.");
        await initDashboard(); // Daten neu laden
      }
    } catch (err) {
      console.error("Upload failed:", err);
    } finally {
      setIsUploading(false);
    }
  };

  const handleSaveSettings = async () => {
    setIsSaving(true);
    try {
      // 1. Den echten API-Call ausführen
      const res = await fetch(`${API_BASE}/settings`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ 
          default_order_quantity: orderQuantity 
        }),
      });

      if (!res.ok) throw new Error("Fehler beim Speichern der Einstellungen");

      // 2. WICHTIG: Dashboard neu initialisieren
      // Da die Preise im Backend von der Menge abhängen, müssen wir 
      // die Daten neu laden, um die neuen Kosten im UI zu sehen.
      await initDashboard(); 

      setShowSuccess(true);
      setTimeout(() => setShowSuccess(false), 2000);
    } catch (err) {
      console.error("Save Settings failed:", err);
      alert("Einstellungen konnten nicht gespeichert werden.");
    } finally {
      setIsSaving(false);
    }
  };

  const runEvaluation = async (selection) => {
    setIsEvaluating(true);
    try {
      // 1. Wir sammeln für JEDE part_id in 'data' den aktuell gewählten Lieferanten
      const currentChain = Object.keys(data).map(pId => {
        const selectedName = selection[pId];
        // Finde das volle Objekt des Lieferanten in den Daten
        return data[pId]?.find(s => s.supplier_name === selectedName);
      }).filter(Boolean); // Entferne leere Einträge, falls ein Part noch nicht gewählt wurde

      // 2. Sende die FLACHE Liste an das Backend
      const res = await fetch(`${API_BASE}/evaluate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(currentChain) // <--- WICHTIG: Direkt das Array senden!
      });
      
      const result = await res.json();
      setEvaluation(result);
    } catch (err) {
      console.error("Evaluation failed:", err);
    } finally {
      setIsEvaluating(false);
    }
  };

  // --- Logik: Path Drawing ---
  const updateCoords = () => {
    const newCoords = {};
    Object.keys(cardRefs.current).forEach(key => {
      const el = cardRefs.current[key];
      if (el) {
        newCoords[key] = {
          x: el.offsetLeft + el.offsetWidth / 2,
          y: el.offsetTop + el.offsetHeight / 2
        };
      }
    });
    setCoords(newCoords);
  };

  useEffect(() => { initDashboard(); }, []);

  useEffect(() => {
    const timer = setTimeout(updateCoords, 450);
    window.addEventListener('resize', updateCoords);
    return () => {
      clearTimeout(timer);
      window.removeEventListener('resize', updateCoords);
    };
  }, [isLoading, data, userSelection, expandedSuppliers, isSidebarExpanded, activeTab]);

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
      <path d={pathD} stroke={color} strokeWidth="3" fill="none" 
            strokeDasharray={isDashed ? "8,8" : "0"} 
            className="transition-all duration-700 opacity-20" />
    );
  };

  // --- View: DASHBOARD ---
  const renderDashboardView = () => (
    <div className="animate-in fade-in duration-700">
      <div className="sticky top-0 z-40 pb-4 pt-0 -mt-6 bg-slate-950/80 backdrop-blur-md">
        <div className="flex justify-between items-center bg-slate-900/40 py-3 px-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 max-w-6xl mx-auto">
          <div className="space-y-1">
            <h1 className="text-3xl font-black italic tracking-tighter uppercase leading-none text-white flex items-center gap-4">
              Pathfinder 
              {isExpertMode && (
                <span className="text-blue-500 text-[9px] not-italic font-mono bg-blue-500/10 px-2 py-1 rounded border border-blue-500/20 tracking-widest uppercase">
                  EXPERT_MODE
                </span>
              )}
            </h1>
            <p className="text-[8px] text-slate-500 font-mono tracking-[0.4em] uppercase"></p>
          </div>

          <div className="flex gap-8 items-center">
            <div className="text-right px-6 border-r border-white/5">
              <span className="text-[8px] font-bold text-slate-600 uppercase block mb-1 tracking-widest">Cost: User / AI</span>
              <div className="flex items-baseline gap-2">
                <span className={`text-2xl font-mono ${evaluation?.calculator?.total_cost > aiEvaluation?.calculator?.total_cost ? 'text-amber-500' : 'text-emerald-400'}`}>
                  {evaluation?.calculator?.total_cost?.toLocaleString()}€
                </span>
                <span className="text-lg text-slate-800">/</span>
                <span className="text-lg font-mono text-slate-600">
                  {aiEvaluation?.calculator?.total_cost?.toLocaleString()}€
                </span>
              </div>
            </div>

            <div className="text-right">
              <span className="text-[8px] font-bold text-slate-600 uppercase block mb-1 tracking-widest">Stability: User / AI</span>
              <div className="flex items-baseline gap-2">
                <span className={`text-2xl font-mono ${evaluation?.judge?.risk_score > aiEvaluation?.judge?.risk_score ? 'text-amber-500' : 'text-emerald-400'}`}>
                  {((1 - evaluation?.judge?.risk_score || 0) * 100).toFixed(1)}%
                </span>
                <span className="text-lg text-slate-800">/</span>
                <span className="text-lg font-mono text-slate-600">
                  {((1 - aiEvaluation?.judge?.risk_score || 0) * 100).toFixed(1)}%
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
      </div>

      <div className="relative mt-8">
        <svg className="absolute inset-0 w-full h-full pointer-events-none z-0 overflow-visible">
          {renderPath(aiChoice, "#3b82f6", true)}
          {renderPath(userSelection, "#f59e0b")}
        </svg>

        <div className="grid grid-cols-5 gap-x-4 gap-y-6 relative z-10">
          {[1, 2, 3, 4, 5].map(pId => (
            <div key={`h-${pId}`} className="text-center pb-2 border-b border-slate-800/50 mx-4">
               <span className="text-[10px] font-bold text-slate-600 uppercase tracking-[0.4em]">PART {pId}</span>
            </div>
          ))}

          {[0, 1, 2, 3, 4].map(rowIndex => (
            <React.Fragment key={`row-${rowIndex}`}>
              {[1, 2, 3, 4, 5].map(pId => {
                const s = data[pId]?.[rowIndex];
                if (!s) return <div key={`empty-${pId}-${rowIndex}`} />;
                const isAi = aiChoice[pId] === s.supplier_name;
                const isUser = userSelection[pId] === s.supplier_name;
                const refKey = `${pId}-${s.supplier_name}`;
                const isExpanded = expandedSuppliers.includes(refKey);

                return (
                  <div key={refKey} ref={el => cardRefs.current[refKey] = el}
                    className={`relative rounded-[1.2rem] border-2 transition-all duration-500 flex flex-col self-start overflow-hidden backdrop-blur-md
                      ${isUser ? 'border-amber-500 bg-amber-500/[0.07] shadow-xl z-20 scale-[1.02]' : 'border-slate-800/60 bg-slate-900/30 hover:border-slate-700/80'}`}
                  >
                    <div onClick={() => { const n = {...userSelection, [pId]: s.supplier_name}; setUserSelection(n); runEvaluation(n); }} className="p-4 cursor-pointer grow">
                      {isAi && <div className="absolute top-4 right-5 text-blue-500/40"><ShieldCheck size={18} /></div>}
                      <div className={`text-sm font-black tracking-tight mb-2 ${isUser ? 'text-amber-400' : 'text-slate-100'}`}>{s.supplier_name}</div>
                      <div className="text-[13px] font-mono text-slate-500">{s.price.toLocaleString()} €</div>
                    </div>
                    <div onClick={(e) => { e.stopPropagation(); setExpandedSuppliers(prev => prev.includes(refKey) ? prev.filter(id => id !== refKey) : [...prev, refKey]); }} className="h-8 border-t border-white/3 flex items-center justify-center cursor-pointer hover:bg-white/5">
                      <ChevronDown size={18} className={`text-slate-600 transition-all duration-500 ${isExpanded ? 'rotate-180 text-blue-400' : ''}`} />
                    </div>
                    <div className={`px-6 bg-black/20 transition-all duration-500 ease-in-out overflow-hidden ${isExpanded ? 'max-h-125 py-6 border-t border-white/3' : 'max-h-0'}`}>
                      <div className="space-y-4">
                        <DataRow label="Reliability" value={`${(s.reliability * 100).toFixed(0)}%`} />
                        <DataRow label="Lead Time" value={`${s.lead_time_days} Days`} />
                        {isExpertMode && (
                          <>
                            <DataRow label="RF Confidence" value={`${(s.scout_score * 10).toFixed(1)}%`} expertOnly />
                            <DataRow label="Gini Index" value="0.124" expertOnly />
                          </>
                        )}
                        <DataRow label="Country Risk" value={`${(s.country_risk * 100).toFixed(0)}%`} highlight={s.country_risk > 0.4} />
                      </div>
                    </div>
                  </div>
                );
              })}
            </React.Fragment>
          ))}
        </div>
      </div>
    </div>
  );

  const renderSettingsView = () => (
    <div className="max-w-4xl animate-in fade-in zoom-in-95 duration-500 mx-auto pt-10 px-6">
      <h2 className="text-3xl font-black tracking-tighter uppercase italic text-white mb-12">
        System Settings
      </h2>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* DATA MANAGEMENT CARD */}
        <div className="bg-slate-900/40 p-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 backdrop-blur-md flex flex-col justify-between">
          <div>
            <div className="flex items-center gap-3 mb-4">
              <div className="p-2 bg-blue-500/10 rounded-lg border border-blue-500/20">
                <Binary size={20} className="text-blue-400" />
              </div>
              <h3 className="text-xl font-bold text-white tracking-tight">Datengenerierung</h3>
            </div>
            <p className="text-xs text-slate-500 font-mono uppercase tracking-widest leading-relaxed mb-8">
              Generiert einen neuen synthtischen Pathfinder Datensatz und ersetzt den Alten.
            </p>
          </div>

          <button
            onClick={handleGenerateData}
            disabled={isGenerating}
            className={`
              relative flex items-center justify-center gap-3 px-6 py-4 rounded-2xl font-black transition-all duration-300 overflow-hidden
              ${isGenerating 
                ? 'bg-slate-800 text-slate-500 cursor-not-allowed' 
                : 'bg-blue-600/10 hover:bg-blue-600 text-blue-400 hover:text-white border border-blue-500/20 shadow-lg shadow-blue-900/20 active:scale-95 group'}
            `}
          >
            {isGenerating ? (
              <Loader2 className="animate-spin" size={18} />
            ) : (
              <RefreshCcw size={18} className="group-hover:rotate-180 transition-transform duration-700" />
            )}
            <span className="uppercase tracking-widest text-[10px]">
              {isGenerating ? 'Wird generiert...' : 'Datensatz generieren'}
            </span>
          </button>
        </div>
      {/* CSV UPLOAD CARD */}
      <div className="bg-slate-900/40 p-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 backdrop-blur-md flex flex-col justify-between">
        <div>
            <div className="flex items-center gap-3 mb-4">
            <div className="p-2 bg-blue-500/10 rounded-lg border border-blue-500/20">
                <Activity size={20} className="text-blue-400" />
            </div>
            <h3 className="text-xl font-bold text-white tracking-tight">CSV Import</h3>
            </div>
            <p className="text-xs text-slate-500 font-mono uppercase tracking-widest leading-relaxed mb-8">
            Überschreibt die lokale <code className="text-blue-500/70">.csv</code> mit einer eigenen Datei.
            </p>
        </div>

            <label className={`
                relative flex items-center justify-center gap-3 px-6 py-4 rounded-2xl font-black transition-all duration-300 cursor-pointer overflow-hidden
                ${isUploading 
            ? 'bg-slate-800 text-slate-500 cursor-not-allowed' 
                : 'bg-blue-600/10 hover:bg-blue-600 text-blue-400 hover:text-white border border-blue-500/20 shadow-lg shadow-blue-900/20 active:scale-95 group'}
              `}>
                <input 
                type="file" 
                className="hidden" 
                accept=".csv" 
                onChange={handleFileUpload} 
                disabled={isUploading}
                />
                {isUploading ? (
                <Loader2 className="animate-spin" size={18} />
                ) : (
                <Zap size={18} />
                )}
                <span className="uppercase tracking-widest text-[10px]">
                {isUploading ? 'Kopiere Datei...' : 'CSV Datei auswählen'}
                </span>
            </label>
        </div>
      </div>
      {/* ORDER QUANTITY CARD */}
      <div className="bg-slate-900/40 p-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 backdrop-blur-md flex flex-col justify-between">
        <div>
          <div className="flex items-center gap-3 mb-4">
            <div className="p-2 bg-blue-500/10 rounded-lg border border-blue-500/20">
              <Package size={20} className="text-blue-400" />
            </div>
            <h3 className="text-xl font-bold text-white tracking-tight">Standardmenge</h3>
          </div>
          <p className="text-xs text-slate-500 font-mono uppercase tracking-widest leading-relaxed mb-8">
            Definiert die globale <code className="text-blue-500/70">order_quantity</code> für die Kostenkalkulation.
          </p>
          
          <div className="relative mb-8">
            <input 
              type="number"
              min="0"
              value={orderQuantity}
              onChange={(e) => setOrderQuantity(Math.max(0, parseInt(e.target.value) || 0))}
              className={`
                w-full 
                bg-black/40 
                border border-white/10 
                rounded-xl 
                px-4 py-3 
                text-blue-400 
                font-mono text-xl 
                
                /* --- HIER SIND DIE FIXES --- */
                focus:outline-none          /* Schaltet die weiße Standard-Box aus */
                focus:ring-2               /* Aktiviert einen neuen, dünnen Ring */
                focus:ring-blue-500/40   /* Setzt die Farbe auf Lila mit 40% Deckkraft */
                focus:border-blue-500/50  /* Optional: Macht den Rahmen selbst auch lila */
                
                transition-all duration-200 /* Für einen weichen Übergang */
              `}
            />
            <span className="absolute right-4 top-1/2 -translate-y-1/2 text-[10px] text-slate-600 uppercase font-black tracking-widest pointer-events-none">
              Units
            </span>
          </div>
        </div>

        <button
          onClick={handleSaveSettings}
          disabled={isSaving}
          className={`
            relative flex items-center justify-center gap-3 px-6 py-4 rounded-2xl font-black transition-all duration-300 overflow-hidden
            ${isSaving 
              ? 'bg-slate-800 text-slate-500' 
              : showSuccess 
                ? 'bg-blue-500/20 text-blue-400 border border-blue-500/40'
                : 'bg-blue-600/10 hover:bg-blue-600 text-blue-400 hover:text-white border border-blue-500/20 shadow-lg shadow-blue-900/20 active:scale-95 group'}
          `}
        >
          {isSaving ? (
            <Loader2 className="animate-spin" size={18} />
          ) : showSuccess ? (
            <Check size={18} />
          ) : (
            <Save size={18} className="group-hover:-translate-y-0.5 transition-transform" />
          )}
          <span className="uppercase tracking-widest text-[10px]">
            {isSaving ? 'Speichere...' : showSuccess ? 'Gespeichert' : 'Einstellung übernehmen'}
          </span>
        </button>
      </div>
    </div>
  );

  return (
    <div className="flex bg-slate-950 min-h-screen text-slate-200 font-sans selection:bg-blue-500/30">
      {/* SIDEBAR NAVIGATION */}
      <aside className={`fixed left-0 top-0 h-full bg-slate-900/60 border-r border-white/5 backdrop-blur-2xl z-50 transition-all duration-300 flex flex-col ${isSidebarExpanded ? 'w-64' : 'w-20'}`}>
        <div className="p-6 flex items-center justify-between">
          {isSidebarExpanded && <span className="font-black italic text-xl tracking-tighter text-white">Pathfinder</span>}
          <button onClick={() => setIsSidebarExpanded(!isSidebarExpanded)} className="p-2 hover:bg-white/10 rounded-xl mx-auto transition-all">
            <ChevronDown size={20} className={`transform transition-transform duration-500 ${isSidebarExpanded ? 'rotate-90' : '-rotate-90'}`} />
          </button>
        </div>
        <nav className="grow mt-8 px-3 space-y-2">
          {visibleNavItems.map((item) => (
            <div key={item.id} onClick={() => setActiveTab(item.id)}
              className={`flex items-center p-4 rounded-2xl cursor-pointer transition-all group relative
                ${activeTab === item.id ? 'bg-blue-600/15 text-blue-400 border border-blue-500/20 shadow-lg shadow-blue-900/10' : 'hover:bg-white/5 text-slate-500 hover:text-slate-200'}`}
            >
              <div className="min-w-6 flex justify-center">{item.icon}</div>
              {isSidebarExpanded && <span className="ml-4 font-bold tracking-tight">{item.label}</span>}
            </div>
          ))}
        </nav>

        {/* NEU: EXPERT MODE SWITCH AM UNTEREN ENDE */}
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
                onChange={() => setIsExpertMode(!isExpertMode)} 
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

      {/* MAIN CONTENT AREA */}
      <main className={`grow transition-all duration-300 relative ${isSidebarExpanded ? 'ml-64' : 'ml-20'}`}>
        <div className="p-12 max-w-400 mx-auto">
          
          {/* TAB: DASHBOARD */}
          {activeTab === 'dashboard' && renderDashboardView()}
          
          {/* TAB: MODEL INSIGHTS */}
          {activeTab === 'analytics' && <ModelInsightsView />}
          
          {/* TAB: DECISION LOGIC (Übergabe der 25 Kandidaten via 'data') */}
          {activeTab === 'logic' && <DecisionLogicView judgeCandidates={data} />}
          
          {/* TAB: SETTINGS */}
          {activeTab === 'settings' && renderSettingsView()}
          
        </div>
      </main>
    </div>
  );
};

export default App;