import React, { useState, useEffect, useRef } from 'react';
import { 
  RefreshCcw, ShieldCheck, ChevronDown, LayoutDashboard, 
  Settings, Activity, Binary, MapPin, Route
} from 'lucide-react';
import jsyaml from 'js-yaml';

// IMPORT DER EXTERNEN KOMPONENTEN
import ModelInsightsView from './components/ModelInsightsView';
import DecisionLogicView from './components/DecisionLogicView';
import SettingsView from './components/SettingsView';
import LocalizationView from './components/LocalizationView';

const API_BASE = "http://localhost:8000/api/v1";

// --- Hilfskomponente für Datenzeilen ---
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
  const [isTraining, setIsTraining] = useState(false);
  const [complianceYaml, setComplianceYaml] = useState('{}'); 
  const [isValidYaml, setIsValidYaml] = useState(true);
  const [config, setConfig] = useState(null);
  const [settings, setSettings] = useState(null);
  
  // --- Visual States (Paths) ---
  const [coords, setCoords] = useState({});
  const cardRefs = useRef({});

  // --- Navigation Configuration ---
  const navItems = [
    { id: 'dashboard', label: 'Dashboard', icon: <LayoutDashboard size={20} />, minLevel: 'user' },
    { id: 'localization', label: 'Localization', icon: <MapPin size={20} />, minLevel: 'user' },
    { id: 'analytics', label: 'Model Insights', icon: <Activity size={20} />, minLevel: 'expert' },
    { id: 'logic', label: 'Decision Logic', icon: <Binary size={20} />, minLevel: 'expert' },
    { id: 'settings', label: 'Settings', icon: <Settings size={20} />, minLevel: 'user' },
  ];

  const visibleNavItems = navItems.filter(item => item.minLevel === 'user' || isExpertMode);

  // --- Logik: Data Fetching & API ---
  const initDashboard = async () => {
    setIsLoading(true);
    try {
      const optRes = await fetch(`${API_BASE}/optimize`, { method: 'POST' });
      const optData = await optRes.json();
      
      const recommended = {};
      const supplierData = {};
      
      for (let pId = 1; pId <= 5; pId++) {
        const propRes = await fetch(`${API_BASE}/proposals/${pId}`);
        const propData = await propRes.json();
        
        supplierData[pId] = propData.proposals.map(supplier => ({
          ...supplier,
          part_id: pId 
        }));
        
        const rec = optData.recommended_selection.find(s => Number(s.part_id) === pId);
        if (rec) {
          recommended[pId] = rec.supplier_name;
        }
      }

      setData(supplierData);
      setAiChoice(recommended);
      setUserSelection(recommended);
      setEvaluation(optData);
      setAiEvaluation(optData);
      
    } catch (err) { 
      console.error("Init failed:", err); 
    } finally { 
      setIsLoading(false); 
    }
  };

  const fetchSettings = async () => {
    const res = await fetch(`${API_BASE}/settings`);
    const result = await res.json();
    
    // 1. Logik-Daten für die App
    setSettings(result.data); 
    
    // 2. RAW-Inhalt direkt in den Editor (BEHÄLT KOMMENTARE!)
    setComplianceYaml(result.raw); 
  };

  const handleGenerateData = async () => {
    setIsGenerating(true);
    try {
      const res = await fetch(`${API_BASE}/generate_data`, { method: 'POST' });
      const result = await res.json();
      if (result.status === "success") {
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
      const res = await fetch(`${API_BASE}/upload_csv`, { method: 'POST', body: formData });
      const result = await res.json();
      if (result.status === "success") {
        await initDashboard();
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
    
    setSettings(result.data);
    setComplianceYaml(result.raw); // Hier setzt du jetzt das Rohtext-Feld!
    setIsValidYaml(true);
  };

  const handleTrainModel = async () => {
    setIsTraining(true);
    try {
      const res = await fetch(`${API_BASE}/train`, { method: 'POST' });
      const result = await res.json();
      if (result.status === "success") {
        alert("Training erfolgreich abgeschlossen: " + result.message);
        await initDashboard(); // Dashboard aktualisieren, falls sich Modell-Outputs geändert haben
      }
    } catch (err) {
      console.error("Training failed:", err);
      alert("Fehler beim Training.");
    } finally {
      setIsTraining(false);
    }
  };

  const runEvaluation = async (selection) => {
    setIsEvaluating(true);
    try {
      const currentChain = Object.keys(data).map(pId => {
        const selectedName = selection[pId];
        return data[pId]?.find(s => s.supplier_name === selectedName);
      }).filter(Boolean);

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
    setComplianceYaml(newVal);
    try {
      jsyaml.load(newVal); // Validierung mit dem YAML-Parser
      setIsValidYaml(true);
    } catch (e) {
      setIsValidYaml(false); // Validierungsfehler für das UI
    }
  };

  // --- Speichern-Logik (Backend-Anbindung) ---
  const handleSave = async (isExpertUpdate = false) => {
    setIsSaving(true);
    try {
      const currentConfig = jsyaml.load(complianceYaml);
      // Mengen aus dem State injizieren
      currentConfig.inventory_settings.part_specific_quantities = settings.inventory_settings.part_specific_quantities;
      const updatedYaml = jsyaml.dump(currentConfig);
      
      const res = await fetch(`${API_BASE}/settings`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ raw_content: updatedYaml }),
      });

      if (!res.ok) throw new Error(await res.text());
      
      // LOGIK-WEICHE:
      if (isExpertUpdate) {
        // Bei Compliance-Änderung: Modell muss neu lernen
        await handleTrainModel(); 
      } else {
        // Bei reiner Mengenänderung: Einfach nur Dashboard neu berechnen
        // Wir rufen initDashboard auf, um die neuen Synergien zu ziehen
        await initDashboard();
      }
      
      setShowSuccess(true);
    } catch (err) {
      console.error("Save Error:", err);
      alert("Speichern fehlgeschlagen: " + err.message);
    } finally {
      setIsSaving(false);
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

  useEffect(() => { 
    initDashboard();
    fetchSettings();
   }, []);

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
      
      {/* HEADER - Jetzt exakt identisch mit Settings/DecisionLogic aufgebaut */}
      <div className="sticky top-0 z-40 pb-4 pt-0 -mt-6 bg-slate-950/80 backdrop-blur-md">
        <div className="flex justify-between items-center bg-slate-900/40 py-3 px-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 max-w-6xl mx-auto min-h-20">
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
            {/* COST SECTION */}
            <div className="text-right px-6 border-r border-white/5">
              <span className="text-[8px] font-bold text-slate-600 uppercase block mb-1 tracking-widest">
                Cost: User / AI
              </span>
              <div className="flex items-baseline gap-2">
                <span className={`text-2xl font-mono ${
                  evaluation?.calculator?.total_cost < aiEvaluation?.calculator?.total_cost 
                    ? 'text-emerald-400' // Günstiger -> Grün
                    : evaluation?.calculator?.total_cost > aiEvaluation?.calculator?.total_cost 
                      ? 'text-amber-500' // Teurer -> Amber
                      : 'text-slate-600'  // Gleich -> Neutral
                }`}>
                  {evaluation?.calculator?.total_cost?.toLocaleString()}€
                </span>
                <span className="text-lg text-slate-800">/</span>
                <span className="text-lg font-mono text-slate-600">
                  {aiEvaluation?.calculator?.total_cost?.toLocaleString()}€
                </span>
              </div>
            </div>

            {/* STABILITY SECTION */}
            <div className="text-right">
              <span className="text-[8px] font-bold text-slate-600 uppercase block mb-1 tracking-widest">
                Stability: User / AI
              </span>
              <div className="flex items-baseline gap-2">
                <span className={`text-2xl font-mono ${
                  evaluation?.judge?.risk_score < aiEvaluation?.judge?.risk_score 
                    ? 'text-emerald-400' // Weniger Risiko -> Grün
                    : evaluation?.judge?.risk_score > aiEvaluation?.judge?.risk_score 
                      ? 'text-amber-500' // Mehr Risiko -> Amber
                      : 'text-slate-600'  // Gleich -> Neutral
                }`}>
                  {((1 - (evaluation?.judge?.risk_score || 0)) * 100).toFixed(1)}%
                </span>
                <span className="text-lg text-slate-800">/</span>
                <span className="text-lg font-mono text-slate-600">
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
      </div>

      <div className="relative mt-8">
        <svg className="absolute inset-0 w-full h-full pointer-events-none z-0 overflow-visible">
          {renderPath(aiChoice, "#3b82f6", true)}
          {renderPath(userSelection, "#f59e0b")}
        </svg>

        <div className="grid grid-cols-5 gap-x-4 gap-y-2 relative z-10 w-full table-fixed">
          {[1, 2, 3, 4, 5].map(pId => (
            <div key={`h-${pId}`} className="text-center pb-2 border-b border-slate-800/50 mx-4">
               <span className="text-[10px] font-bold text-slate-600 uppercase tracking-[0.4em]">Scout {pId}</span>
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
                      <div className={`text-sm font-black tracking-tight mb-2 truncate ${isUser ? 'text-amber-400' : 'text-slate-100'}`}>{s.supplier_name}</div>
                      <div className="text-[13px] font-mono text-slate-500">{s.price.toLocaleString()} €</div>
                    </div>
                    <div onClick={(e) => { e.stopPropagation(); setExpandedSuppliers(prev => prev.includes(refKey) ? prev.filter(id => id !== refKey) : [...prev, refKey]); }} className="h-8 border-t border-white/3 flex items-center justify-center cursor-pointer hover:bg-white/5">
                      <ChevronDown size={18} className={`text-slate-600 transition-all duration-500 ${isExpanded ? 'rotate-180 text-blue-400' : ''}`} />
                    </div>
                    <div className={`px-4 bg-black/20 transition-all duration-500 ease-in-out overflow-hidden ${isExpanded ? 'max-h-125 py-4 border-t border-white/3' : 'max-h-0'}`}>
                      <div className="space-y-1">
                        <DataRow label="Reliability" value={`${(s.reliability * 100).toFixed(0)}%`} />
                        <DataRow label="Lead Time" value={`${s.lead_time_days} Days`} />
                        <DataRow label="Country Risk" value={`${(s.country_risk * 100).toFixed(0)}%`} highlight={s.country_risk > 0.4} />
                        <DataRow label="CO2 / Unit" value={`${s.co2_per_unit || '1.2'} kg`} />
                        <DataRow 
                          label="Discount" 
                          value={`${((s.discount_percent || 0) * 100).toFixed(0)}% (> ${s.discount_threshold || 5000})`} 
                        />
                        <DataRow label="Norm System" value={s.norm_system || 'ISO 9001'} expertOnly />
                        <DataRow label="Tech Stack" value={s.tech_stack || 'Legacy'} expertOnly />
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

  return (
    <div className="flex bg-slate-950 min-h-screen text-slate-200 font-sans selection:bg-blue-500/30">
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

      <main className={`grow transition-all duration-300 relative ${isSidebarExpanded ? 'ml-64' : 'ml-20'}`}>
        <div className="p-12 max-w-400 mx-auto">
          {activeTab === 'dashboard' && renderDashboardView()}
          {activeTab === 'localization' && (<LocalizationView companies={Object.values(data).flat()} />)}
          {activeTab === 'analytics' && (<ModelInsightsView availablePartIds={Object.keys(data).map(Number).sort((a, b) => a - b)} />)}
          {activeTab === 'logic' && <DecisionLogicView judgeCandidates={data} />}
          
          {/* SettingsView Aufruf mit Props */}
          {activeTab === 'settings' && settings && (
            <SettingsView
              data={data}
              API_BASE={API_BASE} 
              settings={settings}
              setSettings={setSettings}
              isExpertMode={isExpertMode}
              isTraining={isTraining}
              handleTrainModel={handleTrainModel}
              isGenerating={isGenerating}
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