import React, { useState, useEffect } from 'react';
import { 
  Activity, BarChart3, Grid3X3, Info, Target, 
  Zap, ShieldCheck, Award, Loader2 
} from 'lucide-react';

const API_BASE = "http://localhost:8000/api/v1";

const ModelInsightsView = () => {
  const [level, setLevel] = useState('scout');
  const [importanceData, setImportanceData] = useState(null);
  const [cmData, setCmData] = useState(null);
  const [isLoading, setIsLoading] = useState(false);

  useEffect(() => {
    const fetchData = async () => {
      setIsLoading(true);
      try {
        const [impRes, cmRes] = await Promise.all([
            fetch(`${API_BASE}/feature_importance?model_type=${level}`),
            fetch(`${API_BASE}/confusion_matrix?model_type=${level}`)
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
  }, [level]);

  // --- Metrik-Berechnung ---
  const calculateMetrics = () => {
    if (!cmData) return null;
    const tp = cmData.matrix[0][0]; 
    const fp = cmData.matrix[0][1]; 
    const fn = cmData.matrix[1][0]; 
    const tn = cmData.matrix[1][1]; 
    const total = tp + fp + fn + tn;

    const acc = (tp + tn) / total;
    const prec = tp / (tp + fp) || 0;
    const rec = tp / (tp + fn) || 0;
    const f1 = 2 * (prec * rec) / (prec + rec) || 0;

    return [
      { label: 'Accuracy', val: acc, icon: <Target size={14} />, color: 'text-blue-400' },
      { label: 'Precision', val: prec, icon: <Zap size={14} />, color: 'text-cyan-400' },
      { label: 'Recall', val: rec, icon: <ShieldCheck size={14} />, color: 'text-emerald-400' },
      { label: 'F1 Score', val: f1, icon: <Award size={14} />, color: 'text-indigo-400' }
    ];
  };

  const metrics = calculateMetrics();

  // --- Loading State ---
  if (isLoading && !importanceData) {
    return (
      <div className="h-[60vh] flex flex-col items-center justify-center text-blue-500/40 animate-pulse">
        <Loader2 className="animate-spin mb-4" size={40} />
        <span className="font-mono text-[10px] uppercase tracking-[0.5em]">Synchronizing Neural Weights...</span>
      </div>
    );
  }

  return (
    <div className="animate-in fade-in slide-in-from-bottom-4 duration-1000">
      {/* HEADER & SWITCHER */}
      <div className="flex justify-between items-end mb-12 bg-slate-900/20 p-8 rounded-[2.5rem] border border-white/5 shadow-xl">
        <div>
          <h2 className="text-3xl font-black tracking-tighter uppercase italic text-white flex items-center gap-3">
            <Activity className="text-blue-500" /> Model Analytics
          </h2>
          <p className="text-[10px] font-mono text-slate-500 tracking-[0.3em] uppercase mt-1">Audit Layer: {level}</p>
        </div>

        <div className="flex bg-slate-950 p-1.5 rounded-2xl border border-white/10 shadow-inner">
          {['scout', 'judge'].map((l) => (
            <button key={l} onClick={() => setLevel(l)}
              className={`px-8 py-2.5 rounded-xl text-[10px] font-black uppercase tracking-[0.2em] transition-all ${
                level === l ? 'bg-blue-600 text-white shadow-lg shadow-blue-500/20' : 'text-slate-600 hover:text-slate-400'
              }`}
            >
              {l} Level
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-10">
        
        {/* LEFT: FEATURE IMPORTANCE */}
        <div className="bg-slate-900/30 border border-white/5 p-10 rounded-[3rem] backdrop-blur-xl shadow-2xl relative overflow-hidden group">
          <h3 className="text-xs font-bold text-slate-400 mb-10 flex items-center gap-3 uppercase tracking-widest">
            <BarChart3 size={16} className="text-blue-500" /> Feature Importance
          </h3>
          <div className="space-y-8">
            {importanceData?.map((item) => (
              <div key={item.name} className="space-y-3">
                <div className="flex justify-between text-[10px] font-mono uppercase tracking-tighter text-slate-500">
                  <span className="text-slate-200">{item.name.replace(/_/g, ' ')}</span>
                  <span className="text-blue-400 font-bold">{(item.value * 100).toFixed(1)}%</span>
                </div>
                <div className="h-1.5 bg-slate-950 rounded-full overflow-hidden border border-white/5">
                  <div className="h-full bg-gradient-to-r from-blue-700 to-cyan-400 shadow-[0_0_15px_rgba(59,130,246,0.3)] transition-all duration-1000 ease-out"
                    style={{ width: `${item.value * 100}%` }} />
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* RIGHT: CONFUSION MATRIX & METRICS */}
        <div className="bg-slate-900/30 border border-white/5 p-10 rounded-[3rem] backdrop-blur-xl shadow-2xl flex flex-col relative overflow-hidden">
          <h3 className="text-xs font-bold text-slate-400 mb-10 flex items-center gap-3 uppercase tracking-widest text-center justify-center">
            <Grid3X3 size={16} className="text-emerald-500" /> Confusion Matrix
          </h3>

          {cmData && (
            <div className="flex-grow">
              <div className="grid grid-cols-2 gap-4 max-w-sm mx-auto mb-12">
                {cmData.matrix.map((row, i) => 
                  row.map((value, j) => {
                    const isCorrect = i === j;
                    const maxVal = Math.max(...cmData.matrix.flat());
                    // Wir berechnen die Intensität für den Hintergrund (0.05 bis 0.8)
                    const intensity = 0.05 + (value / maxVal) * 0.75;
                    
                    return (
                      <div key={`${i}-${j}`} 
                        className={`aspect-square rounded-3xl border flex flex-col items-center justify-center transition-all duration-700 relative overflow-hidden
                        ${isCorrect ? 'border-emerald-500/30' : value > 0 ? 'border-red-500/30' : 'border-white/5 bg-slate-950/50'}`}
                      >
                        {/* Dynamischer Hintergrund-Layer (nur hier wirkt die Transparenz) */}
                        <div 
                          className={`absolute inset-0 transition-all duration-1000 ${isCorrect ? 'bg-emerald-500' : 'bg-red-500'}`}
                          style={{ opacity: value > 0 ? intensity : 0 }} 
                        />

                        {/* Content-Layer (Immer voll sichtbar) */}
                        <div className="relative z-10 flex flex-col items-center p-4">
                          <div className={`text-[10px] mb-2 font-black uppercase tracking-[0.2em] ${
                            isCorrect ? 'text-emerald-400/80' : 'text-red-400/80'
                          }`}>
                            {i === 0 && j === 0 && "True Negative"}
                            {i === 0 && j === 1 && "False Positive"}
                            {i === 1 && j === 0 && "False Negative"}
                            {i === 1 && j === 1 && "True Positive"}
                          </div>

                          <div className="text-4xl font-mono font-black text-white drop-shadow-[0_0_12px_rgba(255,255,255,0.2)]">
                            {value}
                          </div>
                        </div>
                      </div>
                    );
                  })
                )}
              </div>

              {/* CLASSIFICATION METRICS */}
              <div className="grid grid-cols-2 gap-4">
                {metrics?.map((m) => (
                  <div key={m.label} className="bg-slate-950/40 border border-white/5 p-5 rounded-2xl flex flex-col items-center shadow-inner hover:border-white/10 transition-colors group">
                    <div className="flex items-center gap-2 mb-1">
                      <span className={`${m.color} group-hover:scale-110 transition-transform`}>{m.icon}</span>
                      <span className="text-[8px] font-mono text-slate-500 uppercase tracking-widest">{m.label}</span>
                    </div>
                    <span className={`text-xl font-mono font-black ${m.color}`}>
                      {(m.val * 100).toFixed(1)}%
                    </span>
                    <div className="w-12 h-0.5 bg-slate-800 mt-3 rounded-full overflow-hidden">
                      <div className={`h-full bg-current ${m.color}`} style={{ width: `${m.val * 100}%` }} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="mt-8 flex items-start gap-3 p-4 bg-blue-500/5 rounded-2xl border border-blue-500/10 shadow-inner">
            <Info size={14} className="text-blue-400 shrink-0 mt-0.5" />
            <p className="text-[9px] text-slate-500 italic leading-relaxed">
              {level === 'scout' 
                ? "Der Scout Layer validiert individuelle Supplier-Angebote. Fokus: Minimierung von False Positives bei High-Risk Regions." 
                : "Der Judge Layer überwacht die Systemstabilität. Aktuelle Metriken zeigen eine optimale Separation der Entscheidungspfade."}
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};

export default ModelInsightsView;