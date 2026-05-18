// Feature importance + confusion matrix + optional ALE/categorical drill-down (cached queries).
import React, { useState, useEffect, useRef, useMemo } from 'react';
import { useQuery } from '@tanstack/react-query';
import { ResponsiveContainer, AreaChart, Area, XAxis, YAxis,
  CartesianGrid, Tooltip, BarChart, Bar, ReferenceLine } from 'recharts';
import { 
  Activity, BarChart3, Grid3X3, Target, 
  Zap, ShieldCheck, Award, ChevronDown, ChevronRight, X 
} from 'lucide-react';

import { API_V1_BASE } from '../lib/apiConfig';

/** Human-readable axis titles; matches backend SCOUT_FEATURES / JUDGE_FEATURES. */
const FEATURE_AXIS_META = {
  price: { short: 'Price', unit: '€' },
  reliability: { short: 'Reliability', unit: 'score' },
  lead_time_days: { short: 'Lead time', unit: 'days' },
  country_risk: { short: 'Country risk', unit: 'score' },
  co2_per_unit: { short: 'CO₂ per unit', unit: 'kg' },
  discount_threshold: { short: 'Discount threshold', unit: '€' },
  discount_percent: { short: 'Discount', unit: '%' },
  tech_stack_score: { short: 'Tech stack score', unit: '0–1' },
  tech_diversity: { short: 'Tech diversity', unit: 'count' },
  norm_mismatch: { short: 'Norm mismatch', unit: 'normalized' },
  max_country_risk: { short: 'Max country risk', unit: 'score' },
  avg_reliability: { short: 'Avg reliability', unit: 'score' },
  total_cost_norm: { short: 'Total cost', unit: 'normalized' },
  avg_co2_impact: { short: 'Avg CO₂ impact', unit: 'kg' },
  avg_tech_level: { short: 'Avg tech level', unit: 'score' },
  risk_reliability_ratio: { short: 'Risk / reliability', unit: 'ratio' },
  cost_co2_interaction: { short: 'Cost × CO₂ interaction', unit: 'score' },
};

const AXIS_LABEL_STYLE = { fill: '#94a3b8', fontSize: 11, fontWeight: 600 };

function humanizeFeatureName(name) {
  if (!name) return '';
  return name.replace(/_/g, ' ');
}

function getAleXAxisLabel(featureName) {
  const meta = FEATURE_AXIS_META[featureName];
  if (meta) return `${meta.short} (${meta.unit})`;
  const h = humanizeFeatureName(featureName);
  return h ? `${h} (feature value)` : 'Feature value';
}

function getCategoricalXAxisLabel(featureName) {
  const meta = FEATURE_AXIS_META[featureName];
  if (meta) return `${meta.short} (category)`;
  const h = humanizeFeatureName(featureName);
  return h ? `${h} (category)` : 'Category';
}

function AleTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const point = payload[0]?.payload;
  if (!point) return null;

  const xVal = Number(point.x);
  const yVal = Number(point.y);
  const yColor = yVal > 0 ? '#22c55e' : yVal < 0 ? '#ef4444' : '#94a3b8';

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-950 px-4 py-3 text-xs shadow-lg">
      <p className="font-mono text-white">
        <span className="font-semibold">x:</span>{' '}
        {Number.isFinite(xVal)
          ? xVal.toLocaleString(undefined, { maximumFractionDigits: 4 })
          : '—'}
      </p>
      <p className="mt-1 font-mono" style={{ color: yColor }}>
        <span className="font-semibold">y:</span>{' '}
        {Number.isFinite(yVal)
          ? yVal.toLocaleString(undefined, { maximumSignificantDigits: 5 })
          : '—'}
      </p>
    </div>
  );
}

/** Matches dashboard column headers: `part_name` from first supplier row, else `Part {id}`. */
function scoutMaterialLabel(partId, scoutPartLabels) {
  const name = scoutPartLabels?.[partId];
  if (name != null && String(name).trim() !== '') return String(name).trim();
  return `Part ${partId}`;
}

const ModelInsightsView = ({ availablePartIds = [], scoutPartLabels = {} }) => {
  const [modelType, setModelType] = useState('scout');
  const [selectedPart, setSelectedPart] = useState(availablePartIds[0] || 1);
  const [showModeSelector, setShowModeSelector] = useState(false);
  const [activeDetail, setActiveDetail] = useState(null);
  const [isChartReady, setIsChartReady] = useState(false);
  
  const selectorRef = useRef(null);

  useEffect(() => {
    if (availablePartIds.length > 0 && !availablePartIds.includes(selectedPart)) {
      setSelectedPart(availablePartIds[0]); // e.g. scout models list shrinks after retrain
    }
  }, [availablePartIds, selectedPart]);

  const partQueryParam = modelType === 'scout' ? `&part_id=${selectedPart}` : '';
  /** Judge responses do not depend on scout part_id; stable key avoids redundant precache/cache rows. */
  const cachePartKey = modelType === 'judge' ? 'judge' : selectedPart;

  const importanceQuery = useQuery({
    queryKey: ['feature_importance', modelType, cachePartKey],
    queryFn: async () => {
      const res = await fetch(`${API_V1_BASE}/feature_importance?model_type=${modelType}${partQueryParam}`);
      if (!res.ok) throw new Error('feature_importance failed');
      return res.json();
    },
    staleTime: 30 * 60 * 1000,
  });

  const cmQuery = useQuery({
    queryKey: ['confusion_matrix', modelType, cachePartKey],
    queryFn: async () => {
      const res = await fetch(`${API_V1_BASE}/confusion_matrix?model_type=${modelType}${partQueryParam}`);
      if (!res.ok) throw new Error('confusion_matrix failed');
      return res.json();
    },
    staleTime: 30 * 60 * 1000,
  });

  const importanceData = useMemo(() => {
    const impJson = importanceQuery.data;
    if (!impJson) return null;
    return Object.entries(impJson)
      .map(([name, value]) => ({ name, value }))
      .sort((a, b) => b.value - a.value);
  }, [importanceQuery.data]);

  const cmData = cmQuery.data ?? null;
  const isLoading = importanceQuery.isPending || cmQuery.isPending;

  const detailQuery = useQuery({
    queryKey: ['analysis_data', activeDetail?.name, modelType, cachePartKey],
    queryFn: async () => {
      const params = new URLSearchParams({
        feature_name: activeDetail.name,
        model_type: modelType,
        part_id: selectedPart.toString(),
      });
      const response = await fetch(`${API_V1_BASE}/analysis_data?${params.toString()}`);
      if (!response.ok) throw new Error('analysis_data failed');
      return response.json();
    },
    enabled: !!activeDetail,
    staleTime: 30 * 60 * 1000,
  });

  const detailFormatted = useMemo(() => {
    const json = detailQuery.data;
    if (!json) {
      return { detailChartType: null, detailChartData: null };
    }
    if (json.type === 'ale' && Array.isArray(json.feature_values) && Array.isArray(json.ale_values)) {
      const formattedData = json.feature_values.map((val, index) => {
        const rawY = json.ale_values[index];
        const y = Array.isArray(rawY) ? Number(rawY[0]) : Number(rawY);
        return {
          x: Number(val),
          y: Number.isFinite(y) ? y : 0,
          yPos: Number.isFinite(y) && y > 0 ? y : 0,
          yNeg: Number.isFinite(y) && y < 0 ? y : 0,
        };
      });
      return { detailChartType: 'ale', detailChartData: formattedData };
    }
    if (json.type === 'categorical' && Array.isArray(json.categories) && Array.isArray(json.mean_probs)) {
      const formattedData = json.categories.map((category, index) => ({
        x: String(category),
        y: Number(json.mean_probs[index] ?? 0),
      }));
      return { detailChartType: 'categorical', detailChartData: formattedData };
    }
    return { detailChartType: null, detailChartData: null };
  }, [detailQuery.data]);

  const { detailChartType, detailChartData } = detailFormatted;
  const isDetailLoading = detailQuery.isPending;

  useEffect(() => {
    const handleClickOutside = (e) => {
      if (selectorRef.current && !selectorRef.current.contains(e.target)) {
        setShowModeSelector(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  useEffect(() => {
    if (activeDetail) {
      const timer = setTimeout(() => setIsChartReady(true), 300);
      return () => {
        clearTimeout(timer);
        setIsChartReady(false);
      };
    }
  }, [activeDetail]);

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
      
      <div className="sticky top-0 z-50 pb-4 pt-0 -mt-6 bg-slate-950/80 backdrop-blur-md">
        <div className="flex justify-between items-center bg-slate-900/40 py-3 px-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 max-w-6xl mx-auto min-h-20">
          
          <h2 className="text-3xl font-black tracking-tighter uppercase italic text-white flex items-center gap-4">
            <Activity size={20} className="text-blue-400" />
            Model Insights
          </h2>

          <div className="relative" ref={selectorRef}>
            <button 
              onClick={() => setShowModeSelector(!showModeSelector)}
              className="flex items-center gap-4 px-6 py-3 rounded-2xl bg-slate-950 border border-white/10 hover:border-blue-500/50 transition-all shadow-inner"
            >
              <div className="flex flex-col items-start">
                <span className="text-[7px] font-bold text-slate-500 tracking-[0.3em] uppercase">Current View</span>
                <span
                  className="text-sm font-black text-white uppercase italic truncate max-w-[min(20rem,calc(100vw-14rem))] text-right"
                  title={modelType === 'scout' ? scoutMaterialLabel(selectedPart, scoutPartLabels) : undefined}
                >
                  {modelType === 'scout'
                    ? `Scout (${scoutMaterialLabel(selectedPart, scoutPartLabels)})`
                    : 'Judge'}
                </span>
              </div>
              <ChevronDown size={14} className={`text-slate-500 transition-transform ${showModeSelector ? 'rotate-180 text-blue-400' : ''}`} />
            </button>

            {showModeSelector && (
              <div className="absolute top-full mt-3 right-0 w-50 bg-slate-900 border border-white/10 shadow-2xl rounded-2xl p-2 z-60 flex flex-col gap-2 animate-in fade-in zoom-in-95 duration-200">
                
                <button 
                  onClick={() => { setModelType('judge'); setShowModeSelector(false); }}
                  className={`w-full text-left px-4 py-3 rounded-xl text-[10px] font-bold uppercase tracking-widest transition-all ${
                    modelType === 'judge' ? 'bg-blue-900/50 text-blue-100 border border-blue-500/30' : 'text-slate-500 hover:bg-slate-800'
                  }`}
                >
                  Judge
                </button>

                <div className="relative group">
                  <button 
                    onMouseEnter={() => setModelType('scout')}
                    onClick={() => { setModelType('scout'); setShowModeSelector(false); }}
                    className={`w-full flex items-center justify-between px-4 py-3 rounded-xl text-[10px] font-bold uppercase tracking-widest transition-all ${
                      modelType === 'scout' ? 'bg-blue-900/50 text-blue-100 border border-blue-500/30' : 'text-slate-500 hover:bg-slate-800'
                    }`}
                  >
                    Scout
                    <ChevronRight size={12} />
                  </button>

                  <div className="absolute left-full top-0 ml-2 w-48 bg-slate-900 border border-white/10 shadow-2xl rounded-2xl p-2 opacity-0 invisible group-hover:opacity-100 group-hover:visible transition-all duration-200 z-70">
                    <div className="text-[8px] font-black text-slate-600 uppercase tracking-widest mb-2 px-2">Material</div>
                    <div className="bg-slate-950 border border-white/5 rounded-xl p-1 max-h-60 overflow-y-auto custom-scrollbar">
                      {availablePartIds.map(id => (
                        <button
                          key={id}
                          onClick={(e) => { 
                            e.stopPropagation(); 
                            setModelType('scout'); 
                            setSelectedPart(id); 
                            setShowModeSelector(false); 
                          }}
                          title={scoutMaterialLabel(id, scoutPartLabels)}
                          className={`block w-full text-left px-4 py-2.5 rounded-lg text-[9px] font-bold uppercase tracking-widest transition-colors truncate max-w-full ${
                            selectedPart === id 
                              ? 'text-blue-100 bg-blue-900/50' 
                              : 'text-slate-500 hover:text-white hover:bg-white/5'
                          }`}
                        >
                          {scoutMaterialLabel(id, scoutPartLabels)}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      <div className="relative">
        <div className={`grid grid-cols-1 lg:grid-cols-2 gap-10 mt-8 transition-all duration-500 ${isLoading ? 'opacity-30 grayscale blur-[1px]' : 'opacity-100'}`}>
          <div className="bg-slate-900/30 border border-white/5 p-5 rounded-[3rem] backdrop-blur-xl shadow-2xl flex flex-col h-[calc(100vh-220px)] relative overflow-hidden">
            <h3 className="text-xs font-bold text-slate-400 mb-10 flex items-center gap-3 uppercase tracking-widest">
              <BarChart3 size={16} className="text-blue-500" /> Feature Importance
            </h3>
            <div className="space-y-4 overflow-y-auto pr-2 custom-scrollbar">
              {importanceData?.map((item) => (
                <button 
                  key={item.name} 
                  onClick={() => setActiveDetail(item)}
                  className="w-full text-left group block space-y-1 p-2 hover:bg-white/5 rounded-xl transition-colors"
                >
                  <div className="flex justify-between items-center text-[13px] font-mono uppercase tracking-tighter text-slate-500">
                    <span className="text-slate-200 flex items-center gap-2">
                      {item.name.replace(/_/g, ' ')}
                      <ChevronRight
                        size={14}
                        className="shrink-0 text-blue-500 opacity-35 transition-all duration-200 group-hover:opacity-100 group-hover:text-blue-400"
                      />
                    </span>
                    <span className="text-blue-400 font-bold">{(item.value * 100).toFixed(1)}%</span>
                  </div>
                  
                  <div className="h-1 bg-slate-950 rounded-full overflow-hidden border border-white/5">
                    <div 
                      className="h-full bg-linear-to-r from-blue-700 to-cyan-400 transition-all duration-1000 ease-out"
                      style={{ width: `${item.value * 100}%` }} 
                    />
                  </div>
                </button>
              ))}
            </div>
          </div>

          <div className="bg-slate-900/30 border border-white/5 p-5 rounded-[3rem] backdrop-blur-xl shadow-2xl flex flex-col h-[calc(100vh-220px)] relative overflow-hidden">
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
                        const intensity = 0.1 + (value / maxVal) * 0.7; // floor so small counts stay visible
                        return (
                          <div key={`${i}-${j}`} className={`aspect-square rounded-3xl border flex flex-col items-center justify-center transition-all duration-700 relative overflow-hidden ${isCorrect ? 'border-emerald-500/20' : value > 0 ? 'border-red-500/20' : 'border-white/5 bg-slate-950/50'}`}>
                            <div className={`absolute inset-0 transition-all duration-1000 ${isCorrect ? 'bg-emerald-500' : 'bg-red-500'}`} style={{ opacity: value > 0 ? intensity : 0 }} />
                            <div className="relative z-10 flex flex-col items-center p-2 text-center">
                              <div className="text-[8px] mb-1 font-bold uppercase tracking-[0.2em] text-white leading-tight">
                                {i === 0 && j === 0 && "True Negative"}{i === 0 && j === 1 && "False Positive"}{i === 1 && j === 0 && "False Negative"}{i === 1 && j === 1 && "True Positive"}
                              </div>
                              <div className="text-3xl font-mono font-black text-white drop-shadow-md">{value}</div>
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
                      <span className={`text-lg font-mono font-black ${m.color}`}>{(m.val * 100).toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {activeDetail && (
            <div className="absolute inset-0 z-50 bg-slate-950/90 backdrop-blur-xl border border-white/10 rounded-[3rem] p-10 flex flex-col animate-in zoom-in-95 duration-300">
              <button 
                onClick={() => setActiveDetail(null)}
                className="absolute top-8 right-8 p-2 hover:bg-white/10 rounded-full transition-colors"
              >
                <span className="text-white text-2xl font-black">×</span>
              </button>

              <h2 className="text-3xl font-black uppercase tracking-tighter text-white mb-2">
                {detailChartType === 'categorical' ? 'Categorical Analysis' : 'ALE Plot'}: {' '}
                {activeDetail.name.replace(/_/g, ' ')} 
                ({(activeDetail.value * 100).toFixed(1)}%)
              </h2>

              <div className="grow border border-white/5 rounded-3xl p-6 bg-slate-900/50 relative min-h-105">
                {isDetailLoading ? (
                  <div className="flex items-center justify-center h-full text-slate-500 font-mono text-sm uppercase tracking-widest">
                    Loading Data...
                  </div>
                ) : (detailChartData && isChartReady) ? (
                  <div className="h-full min-h-90 w-full">
                    <ResponsiveContainer width="100%" height="100%" minHeight={360}>
                      {detailChartType === 'categorical' ? (
                        <BarChart
                          data={detailChartData}
                          margin={{ top: 12, right: 24, left: 28, bottom: 40 }}
                        >
                          <CartesianGrid strokeDasharray="3 3" stroke="#ffffff05" vertical={false} />
                          <XAxis
                            dataKey="x"
                            stroke="#475569"
                            fontSize={12}
                            tickLine={false}
                            axisLine={false}
                            label={{
                              value: getCategoricalXAxisLabel(activeDetail.name),
                              position: 'insideBottom',
                              offset: -2,
                              fill: AXIS_LABEL_STYLE.fill,
                              fontSize: AXIS_LABEL_STYLE.fontSize,
                              fontWeight: AXIS_LABEL_STYLE.fontWeight,
                            }}
                          />
                          <YAxis
                            stroke="#475569"
                            fontSize={12}
                            tickLine={false}
                            axisLine={false}
                            domain={[0, 1]}
                            tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
                            label={{
                              value: 'Mean predicted probability',
                              angle: -90,
                              position: 'insideLeft',
                              offset: 8,
                              fill: AXIS_LABEL_STYLE.fill,
                              fontSize: AXIS_LABEL_STYLE.fontSize,
                              fontWeight: AXIS_LABEL_STYLE.fontWeight,
                            }}
                          />
                          <Tooltip 
                            cursor={{ fill: '#ffffff05' }} 
                            contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #1e293b', borderRadius: '1rem' }} 
                            formatter={(value) => [
                              `${(Number(value) * 100).toFixed(1)}%`,
                              'Mean probability',
                            ]}
                          />
                          <Bar dataKey="y" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      ) : (
                        <AreaChart
                          data={detailChartData}
                          margin={{ top: 12, right: 24, left: 28, bottom: 40 }}
                        >
                          <defs>
                            <linearGradient id="alePositiveFill" x1="0" y1="0" x2="0" y2="1">
                              <stop offset="5%" stopColor="#22c55e" stopOpacity={0.35}/>
                              <stop offset="95%" stopColor="#22c55e" stopOpacity={0.05}/>
                            </linearGradient>
                            <linearGradient id="aleNegativeFill" x1="0" y1="0" x2="0" y2="1">
                              <stop offset="5%" stopColor="#ef4444" stopOpacity={0.35}/>
                              <stop offset="95%" stopColor="#ef4444" stopOpacity={0.05}/>
                            </linearGradient>
                          </defs>
                          <CartesianGrid strokeDasharray="3 3" stroke="#ffffff05" vertical={false} />
                          <XAxis
                            dataKey="x"
                            type="number"
                            domain={['dataMin', 'dataMax']}
                            stroke="#475569"
                            fontSize={12}
                            tickLine={false}
                            axisLine={false}
                            label={{
                              value: getAleXAxisLabel(activeDetail.name),
                              position: 'insideBottom',
                              offset: -2,
                              fill: AXIS_LABEL_STYLE.fill,
                              fontSize: AXIS_LABEL_STYLE.fontSize,
                              fontWeight: AXIS_LABEL_STYLE.fontWeight,
                            }}
                          />
                          <YAxis
                            stroke="#475569"
                            fontSize={12}
                            tickLine={false}
                            axisLine={false}
                            label={{
                              value: 'Accumulated local effect (Δ probability)',
                              angle: -90,
                              position: 'insideLeft',
                              offset: 4,
                              fill: AXIS_LABEL_STYLE.fill,
                              fontSize: AXIS_LABEL_STYLE.fontSize,
                              fontWeight: AXIS_LABEL_STYLE.fontWeight,
                            }}
                          />
                          <ReferenceLine y={0} stroke="#94a3b8" strokeDasharray="4 4" />
                          <Tooltip content={<AleTooltip />} />
                          <Area 
                            type="monotone" 
                            dataKey="yPos" 
                            stroke="#22c55e"
                            fill="url(#alePositiveFill)" 
                            strokeWidth={3} 
                          />
                          <Area
                            type="monotone"
                            dataKey="yNeg"
                            stroke="#ef4444"
                            fill="url(#aleNegativeFill)"
                            strokeWidth={3}
                          />
                        </AreaChart>
                      )}
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <div className="flex items-center justify-center h-full text-slate-600 font-mono text-sm">
                    No data available
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default ModelInsightsView;