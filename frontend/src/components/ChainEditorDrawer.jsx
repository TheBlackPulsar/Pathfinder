import { useEffect } from 'react';
import {
  ChevronDown,
  ChevronLeft,
  LayoutDashboard,
  RefreshCcw,
  ShieldCheck,
} from 'lucide-react';

const DataRow = ({ label, value, expertOnly = false }) => (
  <div
    className={`flex items-center justify-between border-b border-white/5 py-1 last:border-0 ${
      expertOnly ? 'my-0.5 rounded bg-blue-500/5 px-1' : ''
    }`}
  >
    <span className="text-[9px] font-bold uppercase tracking-tight text-slate-500">{label}</span>
    <span className="font-mono text-[11px] font-medium text-slate-300">{value}</span>
  </div>
);

/**
 * Full-height drawer for picking suppliers per part on the dashboard.
 * @param {object} props
 * @param {boolean} props.open
 * @param {() => void} props.onClose
 */
export default function ChainEditorDrawer({
  open,
  onClose,
  data = {},
  aiChoice = {},
  userSelection = {},
  evaluation = null,
  aiEvaluation = null,
  isEvaluating = false,
  expandedSuppliers = [],
  setExpandedSuppliers,
  visibleCardFields = [],
  onSelectSupplier,
  onResetToAi,
}) {
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (event) => {
      if (event.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  useEffect(() => {
    if (!open) return undefined;
    const prev = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => {
      document.body.style.overflow = prev;
    };
  }, [open]);

  const partIds = [1, 2, 3, 4, 5];

  return (
    <>
      <div
        className={`fixed inset-0 z-[60] bg-slate-950/55 backdrop-blur-sm transition-opacity duration-300 ${
          open ? 'pointer-events-auto opacity-100' : 'pointer-events-none opacity-0'
        }`}
        onClick={onClose}
        aria-hidden={!open}
      />

      {/* z-70 sits above the sidebar so the drawer covers navigation while open. */}
      <aside
        className={`fixed inset-y-0 left-0 z-[70] flex h-full w-[min(100vw-5rem,110rem)] flex-col border-r border-white/10 bg-slate-950/95 shadow-2xl backdrop-blur-xl transition-transform duration-500 ease-out ${
          open ? 'translate-x-0' : '-translate-x-full'
        }`}
        role="dialog"
        aria-modal="true"
        aria-label="Edit supplier chain"
        aria-hidden={!open}
      >
        {/* Close control sits on the left edge so it stays visible over the grid. */}
        {open && (
          <button
            type="button"
            onClick={onClose}
            className="absolute top-1/2 left-0 z-10 flex h-16 w-8 -translate-y-1/2 items-center justify-center rounded-r-xl border border-l-0 border-white/10 bg-slate-900/90 text-slate-300 shadow-lg transition-colors hover:text-white"
            aria-label="Close supplier grid"
          >
            <ChevronLeft size={18} aria-hidden />
          </button>
        )}
        <div className="mx-auto flex w-full max-w-400 shrink-0 items-center justify-between gap-4 border-b border-white/5 px-6 py-4 sm:px-10">
          <div className="flex min-w-0 items-center gap-3">
            <LayoutDashboard size={18} className="shrink-0 text-blue-400" aria-hidden />
            <div className="min-w-0">
              <p className="text-[10px] font-bold uppercase tracking-[0.25em] text-slate-500">
                Main grid
              </p>
              <h2 className="truncate text-lg font-black uppercase italic tracking-tighter text-white">
                Edit your chain
              </h2>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-end gap-4 sm:gap-6">
            <div className="hidden text-right sm:block">
              <span className="mb-0.5 block text-[8px] font-bold uppercase tracking-widest text-slate-400">
                Cost: User / AI
              </span>
              <div className="flex items-baseline gap-1.5 font-mono">
                <span
                  className={`text-xl ${
                    evaluation?.calculator?.total_cost < aiEvaluation?.calculator?.total_cost
                      ? 'text-emerald-400'
                      : evaluation?.calculator?.total_cost > aiEvaluation?.calculator?.total_cost
                        ? 'text-amber-500'
                        : 'text-slate-300'
                  }`}
                >
                  {evaluation?.calculator?.total_cost?.toLocaleString() ?? '—'} €
                </span>
                <span className="text-slate-500">/</span>
                <span className="text-base text-slate-400">
                  {aiEvaluation?.calculator?.total_cost?.toLocaleString() ?? '—'} €
                </span>
              </div>
            </div>

            <div className="hidden text-right md:block">
              <span className="mb-0.5 block text-[8px] font-bold uppercase tracking-widest text-slate-400">
                Stability: User / AI
              </span>
              <div className="flex items-baseline gap-1.5 font-mono">
                <span
                  className={`text-xl ${
                    evaluation?.judge?.risk_score < aiEvaluation?.judge?.risk_score
                      ? 'text-emerald-400'
                      : evaluation?.judge?.risk_score > aiEvaluation?.judge?.risk_score
                        ? 'text-amber-500'
                        : 'text-slate-300'
                  }`}
                >
                  {((1 - (evaluation?.judge?.risk_score || 0)) * 100).toFixed(1)} %
                </span>
                <span className="text-slate-500">/</span>
                <span className="text-base text-slate-400">
                  {((1 - (aiEvaluation?.judge?.risk_score || 0)) * 100).toFixed(1)} %
                </span>
              </div>
            </div>

            <button
              type="button"
              onClick={onResetToAi}
              className="rounded-2xl border border-blue-500/20 bg-blue-600/10 p-3 transition-all hover:bg-blue-600 active:scale-90"
              title="Reset to AI recommendation"
              aria-label="Reset to AI recommendation"
            >
              <RefreshCcw
                size={18}
                className={`text-blue-400 ${isEvaluating ? 'animate-spin' : ''}`}
              />
            </button>
          </div>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-4 py-5 sm:px-8">
          <div className="mx-auto max-w-400 space-y-4">
            <p className="text-center text-[11px] text-slate-500">
              Pick suppliers here. My Chain and Decision Logic update as soon as you close or keep
              exploring.
            </p>

            {partIds.map((pId) => (
              <div key={`drawer-part-${pId}`} className="flex flex-row items-center gap-x-3">
                <div className="flex w-[6.5rem] shrink-0 items-center justify-end sm:w-32">
                  <span className="text-right text-[10px] font-bold uppercase leading-snug tracking-[0.18em] text-slate-500">
                    {data[pId]?.[0]?.part_name || `Part ${pId}`}
                  </span>
                </div>
                <div className="grid min-w-0 flex-1 grid-cols-5 gap-x-2">
                  {[0, 1, 2, 3, 4].map((slotIndex) => {
                    const s = data[pId]?.[slotIndex];
                    if (!s) return <div key={`empty-${pId}-${slotIndex}`} />;
                    const isAi = aiChoice[pId] === s.supplier_name;
                    const isUser = userSelection[pId] === s.supplier_name;
                    const refKey = `drawer-${pId}-${s.supplier_name}`;
                    const isExpanded = expandedSuppliers.includes(refKey);

                    return (
                      <div
                        key={refKey}
                        className={`relative flex flex-col self-start overflow-hidden rounded-[1.1rem] border-2 backdrop-blur-md transition-all duration-300 ${
                          isUser
                            ? 'z-10 scale-[1.02] border-amber-500 bg-amber-500/[0.07] shadow-xl'
                            : 'border-slate-800/60 bg-slate-900/40 hover:border-slate-700/80'
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => onSelectSupplier(pId, s.supplier_name)}
                          className="grow cursor-pointer p-3 text-left"
                        >
                          {isAi && (
                            <div className="absolute top-3 right-3 text-blue-500/40">
                              <ShieldCheck size={16} aria-hidden />
                            </div>
                          )}
                          <div
                            className={`mb-1 truncate text-sm font-black tracking-tight ${
                              isUser ? 'text-amber-400' : 'text-slate-100'
                            }`}
                          >
                            {s.supplier_name}
                          </div>
                          <div className="font-mono text-[12px] text-slate-500">
                            {Number(s.price).toLocaleString()} €
                          </div>
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            setExpandedSuppliers((prev) =>
                              prev.includes(refKey)
                                ? prev.filter((id) => id !== refKey)
                                : [...prev, refKey],
                            )
                          }
                          className="flex h-7 cursor-pointer items-center justify-center border-t border-white/3 hover:bg-white/5"
                          aria-expanded={isExpanded}
                          aria-label={`Toggle details for ${s.supplier_name}`}
                        >
                          <ChevronDown
                            size={16}
                            className={`text-slate-600 transition-transform duration-300 ${
                              isExpanded ? 'rotate-180 text-blue-400' : ''
                            }`}
                          />
                        </button>
                        <div
                          className={`overflow-hidden bg-black/20 px-3 transition-all duration-300 ease-in-out ${
                            isExpanded ? 'max-h-80 border-t border-white/3 py-3' : 'max-h-0'
                          }`}
                        >
                          <div className="space-y-1">
                            {visibleCardFields.includes('reliability') && (
                              <DataRow
                                label="Reliability"
                                value={`${(s.reliability * 100).toFixed(0)} %`}
                              />
                            )}
                            {visibleCardFields.includes('lead_time_days') && (
                              <DataRow label="Lead Time" value={`${s.lead_time_days} Days`} />
                            )}
                            {visibleCardFields.includes('country_risk') && (
                              <DataRow
                                label="Country Risk"
                                value={`${(s.country_risk * 100).toFixed(0)} %`}
                              />
                            )}
                            {visibleCardFields.includes('co2_per_unit') && (
                              <DataRow
                                label="CO2 / Unit"
                                value={`${s.co2_per_unit || '1.2'} kg`}
                              />
                            )}
                            {visibleCardFields.includes('discount') && (
                              <DataRow
                                label="Discount"
                                value={`${((s.discount_percent || 0) * 100).toFixed(0)} % (> ${
                                  s.discount_threshold || 5000
                                })`}
                              />
                            )}
                            {visibleCardFields.includes('norm_system') && (
                              <DataRow
                                label="Norm System"
                                value={s.norm_system || 'ISO 9001'}
                                expertOnly
                              />
                            )}
                            {visibleCardFields.includes('tech_stack') && (
                              <DataRow
                                label="Tech Stack"
                                value={s.tech_stack || 'Legacy'}
                                expertOnly
                              />
                            )}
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
      </aside>
    </>
  );
}

