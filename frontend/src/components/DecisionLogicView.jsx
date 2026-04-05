import React, { useState, useEffect, useCallback } from 'react';
import { 
  Binary, Zap, ShieldCheck, RefreshCcw, 
  AlertTriangle, Code, ChevronRight, Info, Target, Cpu
} from 'lucide-react';

const API_BASE = "http://localhost:8000/api/v1";

const DecisionLogicView = ({ judgeCandidates }) => {
  const [mode, setMode] = useState('scout'); 
  const [selectedIdx, setSelectedIdx] = useState(null);
  const [sample, setSample] = useState(null);
  const [shap, setShap] = useState(null);
  const [anchors, setAnchors] = useState(null);
  const [isLoading, setIsLoading] = useState(false);

  // Kandidaten extrahieren
  const allCandidates = judgeCandidates ? Object.values(judgeCandidates).flat().slice(0, 25) : [];

  const fetchLogic = useCallback(async (inputData, targetLevel, partId = 1) => {
    setIsLoading(true);
    try {
      setSample(inputData);
      const queryPath = `?model_type=${targetLevel}&part_id=${partId}`;
      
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

      if (!shapRes.ok || !anchorRes.ok) throw new Error("XAI Fetch Failed");

      const shapData = await shapRes.json();
      const anchorData = await anchorRes.json();
      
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
      // Part ID 1 als Default für die Anzeige hinzufügen
      const displayData = { part_id: 1, ...data };
      fetchLogic(displayData, 'scout', 1);
    } catch (err) { 
      console.error(err); 
      setIsLoading(false); 
    }
  };

  const handleCandidateSelect = (candidate, index) => {
    setMode('scout');
    setSelectedIdx(index);
    
    // Mapping: part_id steht jetzt oben im Objekt für die UI-Anzeige
    const scoutInput = {
      part_id: candidate.part_id || 1,
      price: candidate.price || 0,
      reliability: candidate.reliability || 0,
      lead_time_days: candidate.lead_time_days || 0,
      country_risk: candidate.country_risk || 0,
      co2_per_unit: candidate.co2_per_unit || 0,
      discount_threshold: candidate.discount_threshold || 5000,
      discount_percent: candidate.discount_percent || 0.05
    };

    fetchLogic(scoutInput, 'scout', candidate.part_id || 1);
  };

  useEffect(() => { handleRandomScout(); }, []);

  return (
    <div className="animate-in fade-in slide-in-from-bottom-8 duration-1000">
      
      {/* HEADER */}
      <div className="animate-in fade-in duration-700">
      <div className="sticky top-0 z-40 pb-4 pt-0 -mt-6 bg-slate-950/80 backdrop-blur-md">
        <div className="flex justify-between items-center bg-slate-900/40 py-3 px-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 max-w-6xl mx-auto min-h-20">
          <div className="space-y-1">
            <h1 className="text-3xl font-black italic tracking-tighter uppercase leading-none text-white flex items-center gap-4">
              Decision Logic 
            </h1>
          </div>
        </div>
      </div>
    </div>
      
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-8 mt-8">
        
        {/* SIDEBAR */}
        <div className="lg:col-span-1 space-y-6">
          <div className="bg-slate-900/40 border border-white/5 rounded-[2.5rem] p-6 backdrop-blur-xl shadow-2xl">
            <h3 className="text-[10px] font-black text-slate-500 uppercase tracking-[0.3em] mb-6 px-2 text-center">Diagnostic Target</h3>
            
            <button 
              onClick={handleRandomScout}
              className={`w-full p-5 rounded-2xl border transition-all flex items-center gap-4 group mb-6
                ${selectedIdx === null ? 'bg-blue-500/10 border-blue-500/40 shadow-lg' : 'bg-slate-950/40 border-white/5 opacity-60 hover:opacity-100'}`}
            >
              <Zap size={18} className={selectedIdx === null ? 'text-blue-400' : 'text-slate-500'} />
              <div className="text-left">
                <div className="text-[10px] font-black uppercase text-white tracking-widest">Random Scout</div>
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
                  <div className="truncate">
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

        {/* MAIN CONTENT */}
        <div className="lg:col-span-3 space-y-8">
          {isLoading ? (
            <div className="h-[70vh] flex flex-col items-center justify-center bg-slate-900/20 rounded-[3rem] border border-white/5">
              <RefreshCcw className="animate-spin text-blue-500 mb-6" size={40} />
              <p className="font-mono text-[10px] text-slate-500 tracking-[0.5em] uppercase">Analyzing Logic Path...</p>
            </div>
          ) : (
            <>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                {/* INPUT FEATURES GRID */}
                <div className="bg-slate-900/40 border border-white/5 p-8 rounded-[2.5rem] backdrop-blur-xl shadow-xl">
                  <h3 className="text-[10px] font-black text-slate-500 uppercase tracking-widest mb-6 flex items-center gap-2">
                    <Target size={14} className="text-blue-500" /> Active Features
                  </h3>
                  <div className="grid grid-cols-2 gap-x-6 gap-y-3">
                    {sample && Object.entries(sample).map(([k, v]) => (
                      <div key={k} className={`flex flex-col border-b border-white/5 pb-2 ${k === 'part_id' ? 'border-blue-500/30 bg-blue-500/5 rounded-t-lg px-2' : ''}`}>
                        <span className={`text-[8px] uppercase font-bold tracking-tighter ${k === 'part_id' ? 'text-blue-400' : 'text-slate-600'}`}>
                          {k.replace(/_/g, ' ')}
                        </span>
                        <span className={`text-xs font-mono ${k === 'part_id' ? 'text-blue-300 font-bold' : 'text-slate-200'}`}>
                          {typeof v === 'number' && k !== 'part_id' ? v.toFixed(3) : v}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="bg-slate-900/40 border border-white/5 p-8 rounded-[2.5rem] backdrop-blur-xl shadow-xl flex flex-col justify-center">
                  <h3 className="text-[10px] font-black text-amber-500 uppercase tracking-widest mb-6 flex items-center gap-2 justify-center">
                    <AlertTriangle size={14} /> Logic Anchors
                  </h3>
                  <div className="space-y-3 text-center">
                    {anchors?.critical_thresholds.slice(0, 3).map((text, i) => (
                      <div key={i} className="p-3 bg-amber-500/5 rounded-xl border border-amber-500/10 text-[10px] text-slate-400 italic">
                        {text}
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* SHAP WATERFALL */}
              <div className="bg-slate-900/40 border border-white/5 p-10 rounded-[3rem] backdrop-blur-xl relative overflow-hidden shadow-2xl">
                <div className="flex justify-between items-start mb-12">
                  <h3 className="text-xs font-bold text-slate-400 flex items-center gap-3 uppercase tracking-widest">
                    <Binary size={18} className="text-emerald-500" /> Impact Score (SHAP)
                  </h3>
                  <div className="text-right">
                    <span className="text-[8px] font-mono text-slate-500 uppercase block tracking-widest">Model Base</span>
                    <span className="text-xl font-mono text-white font-black italic">{shap?.base_value.toFixed(4)}</span>
                  </div>
                </div>

                <div className="space-y-4 relative py-4">
                  <div className="absolute left-1/2 top-0 bottom-0 w-px bg-white/10 border-l border-dashed border-white/10 z-0" />
                  {shap?.feature_names.map((name, i) => {
                    const val = shap.shap_values[i];
                    const isPos = val > 0;
                    const maxAbsVal = Math.max(...shap.shap_values.map(Math.abs), 0.1);
                    const widthPercent = (Math.abs(val) / maxAbsVal) * 35; 

                    return (
                      <div key={name} className="relative flex items-center w-full h-10 z-10 group/row">
                        {!isPos && (
                          <div className="absolute left-0 w-[42%] text-left">
                            <span className="text-[10px] font-mono uppercase text-emerald-500/80">{name.replace(/_/g, ' ')}</span>
                          </div>
                        )}
                        <div 
                          className={`absolute h-5 rounded-sm transition-all duration-1000 ${isPos ? 'bg-amber-500' : 'bg-emerald-500'}`}
                          style={{ width: `${widthPercent}%`, left: isPos ? '50%' : 'auto', right: !isPos ? '50%' : 'auto' }}
                        >
                          <span className={`absolute text-[9px] font-black font-mono ${isPos ? 'left-full ml-3 text-amber-400' : 'right-full mr-3 text-emerald-400'}`}>
                            {isPos ? '+' : ''}{val.toFixed(4)}
                          </span>
                        </div>
                        {isPos && (
                          <div className="absolute right-0 w-[42%] text-right">
                            <span className="text-[10px] font-mono uppercase text-amber-500/80">{name.replace(/_/g, ' ')}</span>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* LOGIC TREE */}
              <div className="bg-black/60 border border-white/5 p-8 rounded-[2.5rem] font-mono relative overflow-hidden shadow-2xl">
                <div className="flex items-center gap-3 text-blue-500 mb-10">
                  <Cpu size={16} />
                  <span className="text-slate-500 uppercase tracking-widest text-[9px]">Neural Decision Path</span>
                </div>
                <div className="max-h-96 overflow-y-auto pr-4 custom-scrollbar space-y-1">
                  {anchors?.logic_tree.map((line, i) => {
                    const depth = (line.match(/\|/g) || []).length;
                    const isValue = line.includes('value:');
                    const cleanText = line.replace(/[|-]/g, '').trim();
                    return (
                      <div key={i} className="flex items-center" style={{ marginLeft: `${depth * 24}px` }}>
                        {depth > 0 && <div className="w-6 h-px bg-slate-800 mr-3" />}
                        <div className={`my-1 px-4 py-2 rounded-xl text-[10px] border ${isValue ? 'bg-blue-600/20 border-blue-500/40 text-blue-400 font-black' : 'bg-slate-900/50 border-white/5 text-slate-500'}`}>
                          {isValue ? `Outcome: ${cleanText.replace('value:', '').replace(/[[]]/g, '')}` : cleanText}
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