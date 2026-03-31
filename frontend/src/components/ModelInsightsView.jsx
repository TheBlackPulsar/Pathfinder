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
            {/* -mt-6 rückt die Box nach oben, z-40 und sticky top-0 für das Dashboard-Gefühl */}
            <div className="sticky top-0 z-40 pb-4 pt-0 -mt-6 bg-slate-950/80 backdrop-blur-md">
              <div className="flex justify-between items-center bg-slate-900/40 py-3 px-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 max-w-6xl mx-auto">
                <div className="space-y-1">
                  <h2 className="text-3xl font-black tracking-tighter uppercase italic text-white flex items-center gap-3">
                    <Activity className="text-blue-500" /> Model Insights
                  </h2>
                  <p className="text-[10px] font-mono text-slate-500 tracking-[0.3em] uppercase">
                    Audit Layer: {level}
                  </p>
                </div>

                <div className="flex bg-slate-950 p-1.5 rounded-2xl border border-white/10 shadow-inner">
                  {['scout', 'judge'].map((l) => (
                    <button 
                      key={l} 
                      onClick={() => setLevel(l)}
                      className={`px-8 py-2.5 rounded-xl text-[10px] font-black uppercase tracking-[0.2em] transition-all cursor-pointer ${
                        level === l 
                          ? 'bg-blue-600 text-white shadow-lg shadow-blue-500/20' 
                          : 'text-slate-600 hover:text-slate-400'
                      }`}
                    >
                      {l} Level
                    </button>
                  ))}
                </div>
              </div>
            </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 mt-8">
        
        {/* LEFT: FEATURE IMPORTANCE */}
        <div className="bg-slate-900/30 border border-white/5 p-10 rounded-[3rem] backdrop-blur-xl shadow-2xl relative overflow-hidden group flex flex-col h-[calc(100vh-220px)]">
          <h3 className="text-xs font-bold text-slate-400 mb-10 flex items-center gap-3 uppercase tracking-widest">
            <BarChart3 size={16} className="text-blue-500" /> Feature Importance
          </h3>
          <div className="space-y-8">
            {importanceData?.map((item) => (
              <div key={item.name} className="space-y-3">
                <div className="flex justify-between text-[14px] font-mono uppercase tracking-tighter text-slate-500">
                  <span className="text-slate-200">{item.name.replace(/_/g, ' ')}</span>
                  <span className="text-blue-400 font-bold">{(item.value * 100).toFixed(1)}%</span>
                </div>
                <div className="h-1.5 bg-slate-950 rounded-full overflow-hidden border border-white/5">
                  <div className="h-full bg-linear-to-r from-blue-700 to-cyan-400 shadow-[0_0_15px_rgba(59,130,246,0.3)] transition-all duration-1000 ease-out"
                    style={{ width: `${item.value * 100}%` }} />
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* RIGHT: CONFUSION MATRIX & METRICS */}
        <div className="bg-slate-900/30 border border-white/5 p-10 rounded-[3rem] backdrop-blur-xl shadow-2xl flex flex-col relative overflow-hidden h-[calc(100vh-220px)]">
          <h3 className="text-xs font-bold text-slate-400 mb-6 flex items-center gap-3 uppercase tracking-widest text-center justify-center shrink-0">
            <Grid3X3 size={16} className="text-emerald-500" /> Confusion Matrix
          </h3>

          {cmData && (
            <div className="flex flex-col grow justify-between min-h-0"> 
              {/* min-h-0 ist der Trick, damit Flex-Container nicht überlaufen */}
              
              {/* Matrix Bereich - Flex-Grow sorgt dafür, dass er den Hauptplatz einnimmt */}
              <div className="grow flex items-center justify-center py-4">
                <div className="grid grid-cols-2 gap-4 max-w-sm w-full">
                  {cmData.matrix.map((row, i) => 
                    row.map((value, j) => {
                      const isCorrect = i === j;
                      const maxVal = Math.max(...cmData.matrix.flat());
                      const intensity = 0.05 + (value / maxVal) * 0.75;
                      
                      return (
                        <div key={`${i}-${j}`} 
                          className={`aspect-square rounded-3xl border flex flex-col items-center justify-center transition-all duration-700 relative overflow-hidden
                          ${isCorrect ? 'border-emerald-500/30' : value > 0 ? 'border-red-500/30' : 'border-white/5 bg-slate-950/50'}`}
                        >
                          <div 
                            className={`absolute inset-0 transition-all duration-1000 ${isCorrect ? 'bg-emerald-500' : 'bg-red-500'}`}
                            style={{ opacity: value > 0 ? intensity : 0 }} 
                          />

                          <div className="relative z-10 flex flex-col items-center p-2 text-center">
                            <div className="text-[10px] mb-1.5 font-bold uppercase tracking-widest text-white/90 leading-tight">
                              {i === 0 && j === 0 && "True Negative"}
                              {i === 0 && j === 1 && "False Positive"}
                              {i === 1 && j === 0 && "False Negative"}
                              {i === 1 && j === 1 && "True Positive"}
                            </div>
                            <div className="text-3xl font-mono font-black text-white drop-shadow-[0_0_12px_rgba(255,255,255,0.2)]">
                              {value}
                            </div>
                          </div>
                        </div>
                      );
                    })
                  )}
                </div>
              </div>

              {/* CLASSIFICATION METRICS - Fix am unteren Ende durch shrink-0 */}
              <div className="grid grid-cols-2 gap-4 shrink-0 pt-4">
                {metrics?.map((m) => (
                  <div key={m.label} className="bg-slate-950/40 border border-white/5 p-4 rounded-2xl flex flex-col items-center shadow-inner group">
                    <div className="flex items-center gap-2 mb-1">
                      <span className={`${m.color} scale-90`}>{m.icon}</span>
                      <span className="text-[9px] font-mono text-slate-400 uppercase tracking-widest">{m.label}</span>
                    </div>
                    <span className={`text-xl font-mono font-black ${m.color}`}>
                      {(m.val * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default ModelInsightsView;