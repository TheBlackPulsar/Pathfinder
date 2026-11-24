/**
 * One label/value line on a supplier card.
 * @param {object} props
 * @param {string} props.label
 * @param {import('react').ReactNode} props.value
 * @param {boolean} [props.highlight]
 * @param {boolean} [props.expertOnly]
 */
export default function DataRow({ label, value, highlight = false, expertOnly = false }) {
  return (
    <div className={`flex justify-between items-center border-b border-white/5 py-1 last:border-0 ${expertOnly ? 'bg-blue-500/5 px-1 rounded my-0.5' : ''}`}>
      <span className="text-[9px] text-slate-500 uppercase font-bold tracking-tight">
        {label}
      </span>
      <span className={`text-[11px] font-mono font-medium ${highlight ? 'text-red-400' : 'text-slate-300'}`}>
        {value}
      </span>
    </div>
  );
}
