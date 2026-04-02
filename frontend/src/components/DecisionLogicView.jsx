import React, { useState, useEffect, useCallback } from 'react';
import { 
  Binary, Zap, ShieldCheck, RefreshCcw, 
  AlertTriangle, Code, ChevronRight, Info, Target, Cpu
} from 'lucide-react';

const API_BASE = "http://localhost:8000/api/v1";

const DecisionLogicView = ({ judgeCandidates }) => {
  const [mode, setMode] = useState('scout'); // 'scout' (Random) oder 'judge' (Specific Candidate)
  const [selectedIdx, setSelectedIdx] = useState(null);
  const [sample, setSample] = useState(null);
  const [shap, setShap] = useState(null);
  const [anchors, setAnchors] = useState(null);
  const [isLoading, setIsLoading] = useState(false);

  const allCandidates = judgeCandidates ? Object.values(judgeCandidates).flat().slice(0, 25) : [];

  const fetchLogic = useCallback(async (inputData, targetLevel, partId = 1) => {
    setIsLoading(true);
    try {
      setSample(inputData);
      
      // 1. URL mit Query-Parametern für das Backend vorbereiten
      const queryPath = `?model_type=${targetLevel}&part_id=${partId}`;
      
      // 2. Parallele Requests abfeuern
      const [shapRes, anchorRes] = await Promise.all([
        fetch(`${API_BASE}/shap_values${queryPath}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(inputData)
        }),
        fetch(`${API_BASE}/anchors${queryPath}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(inputData)
        })
      ]);

      // 3. Fehlerprüfung (Wichtig!)
      if (!shapRes.ok || !anchorRes.ok) {
        throw new Error("Fehler beim Abrufen der KI-Logik");
      }

      // 4. Daten EINMALIG extrahieren
      const shapData = await shapRes.json();
      const anchorData = await anchorRes.json();
      
      // 5. State setzen
      setShap(shapData);
      setAnchors(anchorData);

    } catch (err) {
      console.error("XAI Fetch Error:", err);
    } finally {
      setIsLoading(false);
    }
  }, []);

  const handleRandomScout = async () => {
    setMode('scout');
    setSelectedIdx(null);
    setIsLoading(true);
    try {
      const res = await fetch(`${API_BASE}/sample_data?model_type=scout`);
      const data = await res.json();
      fetchLogic(data, 'scout');
    } catch (err) { console.error(err); setIsLoading(false); }
  };

  const handleCandidateSelect = (candidate, index) => {
    setMode('judge');
    setSelectedIdx(index);
    
    const judgeInput = {
      geo_spread: candidate.geo_spread || 40.0,
      tech_diversity: candidate.tech_diversity || 2,
      norm_mismatch: candidate.norm_mismatch || 0,
      max_country_risk: candidate.country_risk || 0.5,
      avg_reliability: candidate.reliability || 0.8,
      total_cost_norm: (candidate.price / 2000) || 0.5
    };

    // Auch hier: part_id mitschicken (selbst wenn der Judge sie aktuell global nutzt)
    fetchLogic(judgeInput, 'judge', candidate.part_id);
  };

  useEffect(() => { handleRandomScout(); }, []);

  return (
    <div className="animate-in fade-in slide-in-from-bottom-8 duration-1000">
      
      {/* HEADER BANNER - Identisch zum Dashboard/Insights, aber ohne Switch */}
      <div className="sticky top-0 z-40 pb-4 pt-0 -mt-6 bg-slate-950/80 backdrop-blur-md">
        <div className="flex justify-between items-center bg-slate-900/40 px-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 max-w-6xl mx-auto min-h-21"> 
          {/* min-h-[84px] sorgt dafür, dass die Box genau so hoch bleibt wie die mit Untertext */}
          
          <div className="flex items-center gap-3">
            <h2 className="text-3xl font-black tracking-tighter uppercase italic text-white flex items-center gap-3">
              <Binary className="text-blue-500" /> Decision Logic
            </h2>
          </div>

    {/* Optionaler Platzhalter rechts, damit die Flex-Box stabil bleibt */}
    <div className="w-10"></div> 
  </div>
</div>
      
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-8 mt-8">
        
        {/* SIDEBAR SELECTION */}
        <div className="lg:col-span-1 space-y-6">
          <div className="bg-slate-900/40 border border-white/5 rounded-[2.5rem] p-6 backdrop-blur-xl shadow-2xl">
            <h3 className="text-[10px] font-black text-slate-500 uppercase tracking-[0.3em] mb-6 px-2 text-center">Diagnostic Target</h3>
            
            <button 
              onClick={handleRandomScout}
              className={`w-full p-5 rounded-2xl border transition-all flex items-center gap-4 group mb-6
                ${mode === 'scout' ? 'bg-emerald-500/10 border-emerald-500/40 shadow-lg' : 'bg-slate-950/40 border-white/5 opacity-60 hover:opacity-100'}`}
            >
              <Zap size={18} className={mode === 'scout' ? 'text-emerald-400' : 'text-slate-500'} />
              <div className="text-left">
                <div className="text-[10px] font-black uppercase text-white tracking-widest">Random Scout</div>
                <div className="text-[8px] text-slate-500 font-mono mt-0.5 italic">Global DB Audit</div>
              </div>
            </button>

            <div className="h-px bg-white/5 mb-6" />

            <div className="space-y-2 max-h-125 overflow-y-auto pr-2 custom-scrollbar">
              {allCandidates.map((c, i) => (
                <button 
                  key={i} 
                  onClick={() => handleCandidateSelect(c, i)}
                  className={`w-full p-3.5 rounded-xl border text-left transition-all flex justify-between items-center group
                    ${selectedIdx === i ? 'bg-blue-600/20 border-blue-500/50 shadow-inner' : 'bg-slate-950/20 border-white/5 hover:border-white/10'}`}
                >
                  <div className="truncate pr-4">
                    <div className={`text-[10px] font-mono font-bold truncate ${selectedIdx === i ? 'text-blue-400' : 'text-slate-300'}`}>
                      {c.supplier_name}
                    </div>
                  </div>
                  <ChevronRight size={12} className={selectedIdx === i ? 'text-blue-400' : 'text-slate-800'} />
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* MAIN ANALYSIS AREA */}
        <div className="lg:col-span-3 space-y-8">
          {isLoading ? (
            <div className="h-[70vh] flex flex-col items-center justify-center bg-slate-900/20 rounded-[3rem] border border-white/5">
              <RefreshCcw className="animate-spin text-blue-500 mb-6" size={40} />
              <p className="font-mono text-[10px] text-slate-500 tracking-[0.5em] uppercase">Neural Computation...</p>
            </div>
          ) : (
            <>
              {/* TOP: INPUTS & ANCHORS */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                <div className="bg-slate-900/40 border border-white/5 p-8 rounded-[2.5rem] backdrop-blur-xl">
                  <h3 className="text-[10px] font-black text-slate-500 uppercase tracking-widest mb-6 flex items-center gap-2">
                    <Target size={14} className="text-blue-500" /> Input Features
                  </h3>
                  <div className="grid grid-cols-2 gap-x-6 gap-y-3">
                    {sample && Object.entries(sample).map(([k, v]) => (
                      <div key={k} className="flex flex-col border-b border-white/5 pb-2">
                        <span className="text-[8px] text-slate-600 uppercase font-bold tracking-tighter">{k.replace(/_/g, ' ')}</span>
                        <span className="text-xs font-mono text-slate-200">{typeof v === 'number' ? v.toFixed(3) : v}</span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="bg-slate-900/40 border border-white/5 p-8 rounded-[2.5rem] backdrop-blur-xl">
                  <h3 className="text-[10px] font-black text-amber-500 uppercase tracking-widest mb-6 flex items-center gap-2">
                    <AlertTriangle size={14} /> Critical Logic
                  </h3>
                  <div className="space-y-3">
                    {anchors?.critical_thresholds.slice(0, 3).map((text, i) => (
                      <div key={i} className="p-3 bg-amber-500/5 rounded-xl border border-amber-500/10 text-[10px] text-slate-400 italic">
                        {text}
                      </div>
                    ))}
                  </div>
                </div>
              </div>

                {/* CENTER: SHAP WATERFALL */}
                <div className="bg-slate-900/40 border border-white/5 p-10 rounded-[3rem] backdrop-blur-xl relative overflow-hidden">
                  <div className="flex justify-between items-start mb-12">
                    <h3 className="text-xs font-bold text-slate-400 flex items-center gap-3 uppercase tracking-widest">
                      <Binary size={18} className={mode === 'scout' ? 'text-emerald-500' : 'text-blue-500'} /> Feature Impact
                    </h3>
                    <div className="text-right">
                      <span className="text-[8px] font-mono text-slate-500 uppercase block tracking-widest">Base Value</span>
                      <span className="text-xl font-mono text-white font-black italic">{shap?.base_value.toFixed(4)}</span>
                    </div>
                  </div>

                  <div className="space-y-4 relative py-4">
                    {/* Die vertikale Null-Linie */}
                    <div className="absolute left-1/2 top-0 bottom-0 w-px bg-white/10 border-l border-dashed border-white/10 z-0" />

                    {shap?.feature_names.map((name, i) => {
                      const val = shap.shap_values[i];
                      const isPos = val > 0;
                      // Wir begrenzen die Breite auf 45%, damit sie niemals den Rand berühren
                      const widthPercent = Math.min(Math.abs(val) * 150, 45); 

                      return (
                        <div key={name} className="relative flex items-center w-full h-10 z-10 group/row">
                          
                          {/* LINKER TEXT (Negativ): Ganz links außen */}
                          {!isPos && (
                            <div className="absolute left-0 w-[40%] text-left">
                              <span className="text-[10px] font-mono uppercase text-emerald-500/80 whitespace-nowrap">
                                {name.replace(/_/g, ' ')}
                              </span>
                            </div>
                          )}

                          {/* BALKEN: Startet bei 50% */}
                          <div 
                            className={`absolute h-5 rounded-sm transition-all duration-1000 flex items-center z-10 ${
                              isPos 
                                ? 'bg-amber-500 shadow-[0_0_15px_rgba(245,158,11,0.2)]' 
                                : 'bg-emerald-500 shadow-[0_0_15px_rgba(16,185,129,0.2)]'
                            }`}
                            style={{ 
                              width: `${widthPercent}%`, 
                              left: isPos ? '50%' : 'auto',
                              right: !isPos ? '50%' : 'auto'
                            }}
                          >
                            {/* ZAHLENWERT: Immer am Ende des Balkens */}
                            <span className={`absolute text-[9px] font-black font-mono whitespace-nowrap ${
                              isPos ? 'left-full ml-3 text-amber-400' : 'right-full mr-3 text-emerald-400'
                            }`}>
                              {isPos ? '+' : ''}{val.toFixed(4)}
                            </span>
                          </div>

                          {/* RECHTER TEXT (Positiv): Ganz rechts außen */}
                          {isPos && (
                            <div className="absolute right-0 w-[40%] text-right">
                              <span className="text-[10px] font-mono uppercase text-amber-500/80 whitespace-nowrap">
                                {name.replace(/_/g, ' ')}
                              </span>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>

              {/* BOTTOM: NEURAL PATH VISUALIZER */}
              <div className="bg-black/60 border border-white/5 p-8 rounded-[2.5rem] font-mono relative overflow-hidden group shadow-2xl">
                <div className="flex justify-between items-center mb-10">
                  <div className="flex items-center gap-3 text-blue-500">
                    <Cpu size={16} />
                    <span className="text-slate-500 uppercase tracking-widest text-[9px]">Decision Path</span>
                  </div>
                  <div className="flex gap-1.5 opacity-40">
                    <div className="w-2 h-2 rounded-full bg-slate-700" />
                    <div className="w-2 h-2 rounded-full bg-slate-700" />
                    <div className="w-2 h-2 rounded-full bg-blue-500 animate-pulse" />
                  </div>
                </div>
                
                <div className="max-h-96 overflow-y-auto pr-4 custom-scrollbar space-y-1">
                  {anchors?.logic_tree.map((line, i) => {
                    const depth = (line.match(/\|/g) || []).length;
                    const isValue = line.includes('value:');
                    const cleanText = line.replace(/[|-]/g, '').trim();

                    return (
                      <div key={i} className="flex items-center group/line transition-all duration-300" 
                           style={{ marginLeft: `${depth * 24}px` }}>
                        {depth > 0 && <div className="w-6 h-px bg-slate-800 mr-3 group-hover/line:bg-blue-500/40 transition-colors" />}
                        <div className={`my-1 px-4 py-2 rounded-xl text-[10px] transition-all border
                          ${isValue 
                            ? 'bg-blue-600/20 border-blue-500/40 text-blue-400 font-black shadow-lg shadow-blue-900/20' 
                            : 'bg-slate-900/50 border-white/5 text-slate-500 group-hover/line:text-slate-300 group-hover/line:border-white/10'}`}>
                          {isValue ? (
                            <span className="flex items-center gap-3">
                              <Target size={12} className="animate-pulse" /> CLASSIFICATION_RESULT: {cleanText.replace('value:', '').replace(/[[]]/g, '')}
                            </span>
                          ) : cleanText}
                        </div>
                      </div>
                    );
                  })}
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