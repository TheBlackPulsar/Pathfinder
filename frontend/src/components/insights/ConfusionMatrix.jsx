import { Grid3X3 } from 'lucide-react';

const CELL_LABELS = {
  '0-0': 'True Negative',
  '0-1': 'False Positive',
  '1-0': 'False Negative',
  '1-1': 'True Positive',
};

/**
 * Test-set confusion matrix with derived metrics underneath.
 * @param {object} props
 * @param {{matrix: number[][]} | null} props.cmData
 * @param {{label: string, color: string, icon: import('react').ReactNode, val: number}[] | undefined} props.metrics
 */
export default function ConfusionMatrix({ cmData, metrics }) {
  return (
    <div className="bg-slate-900/30 border border-white/5 p-5 rounded-[3rem] backdrop-blur-xl shadow-2xl flex flex-col h-[calc(100vh-220px)] relative overflow-hidden">
      <h3 className="text-xs font-bold text-slate-400 mb-6 flex items-center gap-3 uppercase tracking-widest justify-center shrink-0">
        <Grid3X3 size={16} className="text-emerald-500" /> Confusion Matrix
      </h3>
      {cmData && (
        <div className="flex flex-col grow justify-between min-h-0">
          <div className="grow flex items-center justify-center py-4">
            <div className="grid grid-cols-2 gap-4 max-w-sm w-full">
              {cmData.matrix.map((row, rowIndex) =>
                row.map((value, columnIndex) => {
                  const isCorrect = rowIndex === columnIndex;
                  const maxVal = Math.max(...cmData.matrix.flat());
                  // Floor opacity so small non-zero counts stay visible.
                  const intensity = 0.1 + (value / maxVal) * 0.7;
                  return (
                    <div key={`${rowIndex}-${columnIndex}`} className={`aspect-square rounded-3xl border flex flex-col items-center justify-center transition-all duration-700 relative overflow-hidden ${isCorrect ? 'border-emerald-500/20' : value > 0 ? 'border-red-500/20' : 'border-white/5 bg-slate-950/50'}`}>
                      <div className={`absolute inset-0 transition-all duration-1000 ${isCorrect ? 'bg-emerald-500' : 'bg-red-500'}`} style={{ opacity: value > 0 ? intensity : 0 }} />
                      <div className="relative z-10 flex flex-col items-center p-2 text-center">
                        <div className="text-[8px] mb-1 font-bold uppercase tracking-[0.2em] text-white leading-tight">
                          {CELL_LABELS[`${rowIndex}-${columnIndex}`]}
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
            {metrics?.map((metric) => (
              <div key={metric.label} className="bg-slate-950/50 border border-white/5 p-3 rounded-2xl flex flex-col items-center shadow-inner">
                <div className="flex items-center gap-2 mb-0.5">
                  <span className={`${metric.color} opacity-60 scale-75`}>{metric.icon}</span>
                  <span className="text-[10px] font-mono text-white-600 uppercase tracking-widest">{metric.label}</span>
                </div>
                <span className={`text-lg font-mono font-black ${metric.color}`}>{(metric.val * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
