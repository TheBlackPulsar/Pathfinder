import React, { useState, useEffect, useRef } from 'react';
import { 
  Activity, BarChart3, Grid3X3, Target, 
  Zap, ShieldCheck, Award, Loader2, ChevronDown 
} from 'lucide-react';

const API_BASE = "http://localhost:8000/api/v1";

const ModelInsightsView = ({ availablePartIds = [] }) => {
  const [level, setLevel] = useState('scout');
  const [selectedPart, setSelectedPart] = useState(availablePartIds[0] || 1);
  const [showPartSelector, setShowPartSelector] = useState(false);
  const [importanceData, setImportanceData] = useState(null);
  const [cmData, setCmData] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  
  const selectorRef = useRef(null);

  useEffect(() => {
    if (availablePartIds.length > 0 && !availablePartIds.includes(selectedPart)) {
      setSelectedPart(availablePartIds[0]);
    }
  }, [availablePartIds, selectedPart]);

  useEffect(() => {
    const fetchData = async () => {
      setIsLoading(true);
      try {
        const partParam = level === 'scout' ? `&part_id=${selectedPart}` : '';
        const [impRes, cmRes] = await Promise.all([
            fetch(`${API_BASE}/feature_importance?model_type=${level}${partParam}`),
            fetch(`${API_BASE}/confusion_matrix?model_type=${level}${partParam}`)
        ]);
        
        const impJson = await impRes.json();
        const cmJson = await cmRes.json();

        setImportanceData(
          Object.entries(impJson)
            .map(([name, value]) => ({ name, value }))
            .sort((a, b) => b.value - a.value)
        );
        setCmData(cmJson);
      } catch (err) { 
        console.error("Analytics Fetch Error:", err); 
      } finally { 
        setIsLoading(false); 
      }
    };
    fetchData();
  }, [level, selectedPart]);

  useEffect(() => {
    const handleClickOutside = (e) => {
      if (selectorRef.current && !selectorRef.current.contains(e.target)) {
        setShowPartSelector(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  const calculateMetrics = () => {
    if (!cmData) return null;
    const [[tp, fp], [fn, tn]] = cmData.matrix;
    const total = tp + fp + fn + tn;
    const acc = (tp + tn) / total;
    const prec = tp / (tp + fp) || 0;
    const rec = tp / (tp + fn) || 0;
    const f1 = 2 * (prec * rec) / (prec + rec) || 0;

    return [
      { label: 'Accuracy', val: acc, icon: <Target size={14} />, color: 'text-blue-400' },
      { label: 'Precision', val: prec, icon: <Zap size={14} />, color: 'text-blue-400' },
      { label: 'Recall', val: rec, icon: <ShieldCheck size={14} />, color: 'text-blue-400' },
      { label: 'F1 Score', val: f1, icon: <Award size={14} />, color: 'text-blue-400' }
    ];
  };

  const metrics = calculateMetrics();

  return (
    <div className="animate-in fade-in slide-in-from-bottom-4 duration-1000 relative">
      
      {/* HEADER AREA - Korrigiert auf Pillen-Design & Match mit anderen Views */}
      <div className="sticky top-0 z-50 pb-4 pt-0 -mt-6 bg-slate-950/80 backdrop-blur-md">
        <div className="flex justify-between items-center bg-slate-900/40 py-3 px-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 max-w-6xl mx-auto min-h-20">
          
          <div className="flex items-center gap-8">
            <h2 className="text-3xl font-black tracking-tighter uppercase italic text-white flex items-center gap-4">
              <Activity size={20} className="text-blue-400" />
              Model Insights
            </h2>

            {/* DYNAMISCHER SCOUT SELECTOR */}
            {level === 'scout' && availablePartIds.length > 0 && (
              <div className="relative" ref={selectorRef}>
                <button 
                  onClick={() => setShowPartSelector(!showPartSelector)}
                  className="flex flex-col items-start px-5 py-1.5 rounded-2xl bg-white/5 border border-white/10 hover:border-blue-500/50 hover:bg-blue-500/10 transition-all group shadow-inner"
                >
                  <span className="text-[7px] font-bold text-slate-500 tracking-[0.3em] uppercase leading-none mb-1">Active Scout</span>
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-black text-blue-400 tracking-tight uppercase italic">
                      Part {selectedPart.toString().padStart(2, '0')}
                    </span>
                    <ChevronDown size={14} className={`text-slate-500 transition-transform duration-300 ${showPartSelector ? 'rotate-180 text-blue-400' : ''}`} />
                  </div>
                </button>

                {showPartSelector && (
                  <div className="absolute top-full mt-3 left-0 min-w-80 bg-slate-900/98 border border-white/10 shadow-[0_30px_60px_rgba(0,0,0,0.8)] rounded-[2.5rem] p-6 backdrop-blur-3xl z-60 animate-in zoom-in-95 duration-200">
                    <div className="text-[10px] font-black text-slate-500 uppercase tracking-[0.2em] mb-5 px-1 flex justify-between items-center">
                      <span>Scout Cluster</span>
                      <span className="text-blue-400 bg-blue-500/10 px-3 py-1 rounded-full border border-blue-500/20">{availablePartIds.length} Units</span>
                    </div>
                    <div className="grid grid-cols-5 gap-4">
                      {availablePartIds.map((id) => (
                        <button
                          key={id}
                          onClick={() => { setSelectedPart(id); setShowPartSelector(false); }}
                          className={`h-12 w-12 rounded-2xl font-mono text-xs font-bold transition-all flex items-center justify-center border
                            ${selectedPart === id 
                              ? 'bg-blue-600 border-blue-400 text-white shadow-lg shadow-blue-500/40 scale-110' 
                              : 'bg-white/5 border-white/5 text-slate-400 hover:bg-white/15 hover:text-white hover:border-white/20'}`}
                        >
                          {id.toString().padStart(2, '0')}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* LEVEL SWITCHER */}
          <div className="flex bg-slate-950 p-1 rounded-2xl border border-white/10 shadow-2xl">
            {['scout', 'judge'].map((l) => (
              <button 
                key={l} 
                onClick={() => setLevel(l)}
                className={`px-6 py-2 rounded-xl text-[9px] font-black uppercase tracking-[0.2em] transition-all cursor-pointer ${
                  level === l 
                    ? 'bg-blue-600 text-white shadow-lg' 
                    : 'text-slate-500 hover:text-slate-300'
                }`}
              >
                {l}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* ORIGINAL CONTENT AREA */}
      <div className={`grid grid-cols-1 lg:grid-cols-2 gap-10 mt-8 transition-all duration-500 ${isLoading ? 'opacity-30 grayscale blur-[1px]' : 'opacity-100'}`}>
        
        {/* FEATURE IMPORTANCE CARD */}
        <div className="bg-slate-900/30 border border-white/5 p-10 rounded-[3rem] backdrop-blur-xl shadow-2xl flex flex-col h-[calc(100vh-220px)] relative overflow-hidden">
          <h3 className="text-xs font-bold text-slate-400 mb-10 flex items-center gap-3 uppercase tracking-widest">
            <BarChart3 size={16} className="text-blue-500" /> Feature Importance
          </h3>
          <div className="space-y-8 overflow-y-auto pr-2 custom-scrollbar">
            {importanceData?.map((item) => (
              <div key={item.name} className="space-y-3">
                <div className="flex justify-between text-[13px] font-mono uppercase tracking-tighter text-slate-500">
                  <span className="text-slate-200">{item.name.replace(/_/g, ' ')}</span>
                  <span className="text-blue-400 font-bold">{(item.value * 100).toFixed(1)}%</span>
                </div>
                <div className="h-1 bg-slate-950 rounded-full overflow-hidden border border-white/5">
                  <div className="h-full bg-linear-to-r from-blue-700 to-cyan-400 transition-all duration-1000 ease-out shadow-[0_0_10px_rgba(59,130,246,0.5)]"
                    style={{ width: `${item.value * 100}%` }} />
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* CONFUSION MATRIX & METRICS CARD */}
        <div className="bg-slate-900/30 border border-white/5 p-10 rounded-[3rem] backdrop-blur-xl shadow-2xl flex flex-col h-[calc(100vh-220px)] relative overflow-hidden">
          <h3 className="text-xs font-bold text-slate-400 mb-6 flex items-center gap-3 uppercase tracking-widest justify-center shrink-0">
            <Grid3X3 size={16} className="text-emerald-500" /> Confusion Matrix
          </h3>

          {cmData && (
            <div className="flex flex-col grow justify-between min-h-0"> 
              <div className="grow flex items-center justify-center py-4">
                <div className="grid grid-cols-2 gap-4 max-w-sm w-full">
                  {cmData.matrix.map((row, i) => 
                    row.map((value, j) => {
                      const isCorrect = i === j;
                      const maxVal = Math.max(...cmData.matrix.flat());
                      const intensity = 0.1 + (value / maxVal) * 0.7;
                      
                      return (
                        <div key={`${i}-${j}`} 
                          className={`aspect-square rounded-3xl border flex flex-col items-center justify-center transition-all duration-700 relative overflow-hidden
                          ${isCorrect ? 'border-emerald-500/20' : value > 0 ? 'border-red-500/20' : 'border-white/5 bg-slate-950/50'}`}
                        >
                          <div 
                            className={`absolute inset-0 transition-all duration-1000 ${isCorrect ? 'bg-emerald-500' : 'bg-red-500'}`}
                            style={{ opacity: value > 0 ? intensity : 0 }} 
                          />
                          <div className="relative z-10 flex flex-col items-center p-2 text-center">
                            <div className="text-[8px] mb-1 font-bold uppercase tracking-[0.2em] text-white leading-tight">
                              {i === 0 && j === 0 && "True Negative"}
                              {i === 0 && j === 1 && "False Positive"}
                              {i === 1 && j === 0 && "False Negative"}
                              {i === 1 && j === 1 && "True Positive"}
                            </div>
                            <div className="text-3xl font-mono font-black text-white drop-shadow-md">
                              {value}
                            </div>
                          </div>
                        </div>
                      );
                    })
                  )}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 shrink-0 pt-4">
                {metrics?.map((m) => (
                  <div key={m.label} className="bg-slate-950/50 border border-white/5 p-3 rounded-2xl flex flex-col items-center shadow-inner">
                    <div className="flex items-center gap-2 mb-0.5">
                      <span className={`${m.color} opacity-60 scale-75`}>{m.icon}</span>
                      <span className="text-[10px] font-mono text-white-600 uppercase tracking-widest">{m.label}</span>
                    </div>
                    <span className={`text-lg font-mono font-black ${m.color}`}>
                      {(m.val * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* UPDATE LOADER */}
      {isLoading && (
        <div className="absolute inset-0 z-60 flex items-center justify-center bg-slate-950/10 backdrop-blur-[1px] pointer-events-none">
          <div className="bg-slate-900 border border-blue-500/30 p-4 rounded-2xl flex items-center gap-3 shadow-2xl animate-in fade-in zoom-in">
            <Loader2 className="animate-spin text-blue-500" size={20} />
            <span className="text-[10px] font-mono text-blue-400 uppercase tracking-widest">Syncing Weights...</span>
          </div>
        </div>
      )}
    </div>
  );
};

export default ModelInsightsView;