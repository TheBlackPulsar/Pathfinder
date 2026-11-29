import { useMemo } from 'react';
import { ChevronDown, Navigation, RefreshCcw, Route, ShieldCheck, SlidersHorizontal } from 'lucide-react';

import { GuideState } from '../guide/GuideChrome';
import DataRow from './DataRow';

const CARD_FIELDS = [
  { id: 'reliability', label: 'Reliability' },
  { id: 'lead_time_days', label: 'Lead Time' },
  { id: 'country_risk', label: 'Country Risk' },
  { id: 'co2_per_unit', label: 'CO2 / Unit' },
  { id: 'discount', label: 'Discount' },
  { id: 'norm_system', label: 'Norm System' },
  { id: 'tech_stack', label: 'Tech Stack' },
];

function chainPath(selection, coords, color, isDashed = false) {
  const partIds = [1, 2, 3, 4, 5];
  let path = '';
  partIds.forEach((partId, index) => {
    if (index < partIds.length - 1) {
      const start = coords[`${partId}-${selection[partId]}`];
      const end = coords[`${partId + 1}-${selection[partId + 1]}`];
      if (start && end) path += ` M ${start.x} ${start.y} L ${end.x} ${end.y}`;
    }
  });
  return (
    <path
      d={path}
      stroke={color}
      strokeWidth="4.5"
      fill="none"
      strokeDasharray={isDashed ? '14 10' : '0'}
      strokeLinecap="round"
      strokeLinejoin="round"
      className="transition-all duration-700 opacity-60"
    />
  );
}

function toggleField(fieldId, setVisibleCardFields) {
  setVisibleCardFields((prev) => {
    if (prev.includes(fieldId)) {
      if (prev.length === 1) return prev;
      return prev.filter((id) => id !== fieldId);
    }
    return [...prev, fieldId];
  });
}

/**
 * Dashboard header, supplier cards and the paths between the selected chain.
 * @param {object} props
 */
export default function DashboardView({
  isExpertMode,
  evaluation,
  aiEvaluation,
  isEvaluating,
  aiChoice,
  userSelection,
  setUserSelection,
  runEvaluation,
  showCardFieldFilters,
  setShowCardFieldFilters,
  visibleCardFields,
  setVisibleCardFields,
  isLoading,
  dashboardPathsRootRef,
  coords,
  cardRefs,
  data,
  expandedSuppliers,
  setExpandedSuppliers,
  setLocalizationSelection,
}) {
  const aiPath = useMemo(() => chainPath(aiChoice, coords, '#3b82f6', true), [aiChoice, coords]);
  const userPath = useMemo(() => chainPath(userSelection, coords, '#f59e0b'), [userSelection, coords]);

  return (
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
                <span className="text-[8px] font-bold text-slate-400 uppercase block mb-1 tracking-widest">Cost: User / AI</span>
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
                  <span className="text-lg font-mono text-slate-400">{aiEvaluation?.calculator?.total_cost?.toLocaleString()}€</span>
                </div>
              </div>
              <div className="text-right">
                <span className="text-[8px] font-bold text-slate-400 uppercase block mb-1 tracking-widest">Stability: User / AI</span>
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
                  <span className="text-lg font-mono text-slate-400">{((1 - (aiEvaluation?.judge?.risk_score || 0)) * 100).toFixed(1)}%</span>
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
                    Card Fields ({visibleCardFields.length}/{CARD_FIELDS.length})
                  </div>
                  <button
                    type="button"
                    onClick={() => setVisibleCardFields(CARD_FIELDS.map((field) => field.id))}
                    className="ml-auto inline-flex min-h-[44px] items-center justify-center rounded-full border border-white/10 bg-slate-950/50 px-4 py-3 text-[10px] font-bold uppercase tracking-wide text-slate-300 transition-all hover:text-white"
                  >
                    Reset
                  </button>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  {CARD_FIELDS.map((field) => {
                    const isActive = visibleCardFields.includes(field.id);
                    return (
                      <button
                        key={field.id}
                        type="button"
                        onClick={() => toggleField(field.id, setVisibleCardFields)}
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
            {aiPath}
            {userPath}
          </svg>
          <div className="relative z-10 flex w-full flex-col gap-y-5">
            {[1, 2, 3, 4, 5].map((partId) => (
              <div key={`part-row-${partId}`} className="flex flex-row items-center gap-x-4">
                <div className="flex w-[7.5rem] shrink-0 items-center justify-end self-center sm:w-36">
                  <span className="text-right text-[10px] font-bold uppercase tracking-[0.2em] text-slate-600 leading-snug">
                    {data[partId]?.[0]?.part_name || `Part ${partId}`}
                  </span>
                </div>
                <div className="grid min-w-0 flex-1 grid-cols-5 gap-x-2">
                  {[0, 1, 2, 3, 4].map((slotIndex) => {
                    const supplier = data[partId]?.[slotIndex];
                    if (!supplier) return <div key={`empty-${partId}-${slotIndex}`} />;
                    const isAi = aiChoice[partId] === supplier.supplier_name;
                    const isUser = userSelection[partId] === supplier.supplier_name;
                    const refKey = `${partId}-${supplier.supplier_name}`;
                    const isExpanded = expandedSuppliers.includes(refKey);
                    return (
                      <div
                        key={refKey}
                        ref={(el) => { cardRefs.current[refKey] = el; }}
                        className={`relative rounded-[1.2rem] border-2 transition-all duration-500 flex flex-col self-start overflow-hidden backdrop-blur-md ${isUser ? 'border-amber-500 bg-amber-500/[0.07] shadow-xl z-20 scale-[1.02]' : 'border-slate-800/60 bg-slate-900/30 hover:border-slate-700/80'}`}
                      >
                        <div onClick={() => { const next = { ...userSelection, [partId]: supplier.supplier_name }; setUserSelection(next); runEvaluation(next); }} className="grow cursor-pointer p-4">
                          {isAi && <div className="absolute top-4 right-5 text-blue-500/40"><ShieldCheck size={18} /></div>}
                          <div className={`mb-2 truncate text-sm font-black tracking-tight ${isUser ? 'text-amber-400' : 'text-slate-100'}`}>{supplier.supplier_name}</div>
                          <div className="font-mono text-[13px] text-slate-500">{supplier.price.toLocaleString()} €</div>
                        </div>
                        <div onClick={(event) => { event.stopPropagation(); setExpandedSuppliers((prev) => (prev.includes(refKey) ? prev.filter((id) => id !== refKey) : [...prev, refKey])); }} className="flex h-8 cursor-pointer items-center justify-center border-t border-white/3 hover:bg-white/5">
                          <ChevronDown size={18} className={`text-slate-600 transition-all duration-500 ${isExpanded ? 'rotate-180 text-blue-400' : ''}`} />
                        </div>
                        <div className={`overflow-hidden bg-black/20 px-4 transition-all duration-500 ease-in-out ${isExpanded ? 'max-h-125 border-t border-white/3 py-4' : 'max-h-0'}`}>
                          <div className="space-y-1">
                            {visibleCardFields.includes('reliability') && <DataRow label="Reliability" value={`${(supplier.reliability * 100).toFixed(0)}%`} />}
                            {visibleCardFields.includes('lead_time_days') && <DataRow label="Lead Time" value={`${supplier.lead_time_days} Days`} />}
                            {visibleCardFields.includes('country_risk') && <DataRow label="Country Risk" value={`${(supplier.country_risk * 100).toFixed(0)}%`} />}
                            {visibleCardFields.includes('co2_per_unit') && <DataRow label="CO2 / Unit" value={`${supplier.co2_per_unit || '1.2'} kg`} />}
                            {visibleCardFields.includes('discount') && (
                              <DataRow label="Discount" value={`${((supplier.discount_percent || 0) * 100).toFixed(0)} % (> ${supplier.discount_threshold || 5000})`} />
                            )}
                            {visibleCardFields.includes('norm_system') && <DataRow label="Norm System" value={supplier.norm_system || 'ISO 9001'} expertOnly />}
                            {visibleCardFields.includes('tech_stack') && <DataRow label="Tech Stack" value={supplier.tech_stack || 'Legacy'} expertOnly />}
                            <button
                              onClick={(event) => {
                                event.stopPropagation();
                                setLocalizationSelection({
                                  supplier_name: supplier.supplier_name,
                                  lat: supplier.lat,
                                  lng: supplier.lng,
                                  city: supplier.city,
                                  country: supplier.country,
                                  part_id: partId,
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
}
