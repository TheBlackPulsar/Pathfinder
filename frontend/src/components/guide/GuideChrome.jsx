import { Fragment } from 'react';
import { RefreshCcw } from 'lucide-react';

const LAMP = {
  clear: { dot: 'bg-emerald-400', text: 'text-emerald-200', ring: 'border-emerald-500/30 bg-emerald-500/10' },
  stable: { dot: 'bg-emerald-400', text: 'text-emerald-200', ring: 'border-emerald-500/30 bg-emerald-500/10' },
  close: { dot: 'bg-amber-400', text: 'text-amber-100', ring: 'border-amber-500/30 bg-amber-500/10' },
  warning: { dot: 'bg-amber-400', text: 'text-amber-100', ring: 'border-amber-500/30 bg-amber-500/10' },
  unlikely: { dot: 'bg-rose-400', text: 'text-rose-100', ring: 'border-rose-500/30 bg-rose-500/10' },
  critical: { dot: 'bg-rose-400', text: 'text-rose-100', ring: 'border-rose-500/30 bg-rose-500/10' },
};

/** Colored status pill used on guide pages. */
export function StatusLamp({ tone = 'warning', label }) {
  const style = LAMP[tone] || LAMP.warning;
  return (
    <span className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-sm font-semibold ${style.ring} ${style.text}`}>
      <span className={`size-2.5 rounded-full ${style.dot}`} aria-hidden />
      {label}
    </span>
  );
}

/** Sticky page title bar shared by My Chain and Decision Patterns. */
export function GuideHeader({ icon, title, children }) {
  return (
    <div className="sticky top-0 z-40 pb-4 pt-0 -mt-6 bg-slate-950/80 backdrop-blur-md">
      <div className="mx-auto flex min-h-20 max-w-6xl items-center justify-between gap-6 rounded-4xl border border-white/10 bg-slate-900/40 px-6 py-3 shadow-2xl ring-1 ring-white/5 sm:px-8">
        <h1 className="flex items-center gap-4 text-3xl font-black uppercase italic tracking-tighter text-white">
          {icon}
          {title}
        </h1>
        {children}
      </div>
    </div>
  );
}

/** Bordered content block with a section title. */
export function GuideSection({ title, children }) {
  return (
    <section className="rounded-[2rem] border border-white/10 bg-slate-900/40 p-6 shadow-2xl backdrop-blur-xl sm:p-8">
      <h2 className="text-xl font-semibold tracking-tight text-white">{title}</h2>
      <div className="mt-4 space-y-4 text-base leading-relaxed text-slate-200">{children}</div>
    </section>
  );
}

/**
 * Tabbed explanation panel.
 * @param {object} props
 * @param {{id: string, label: string}[]} props.tabs
 * @param {string} props.active
 * @param {(id: string) => void} props.onChange
 * @param {boolean} [props.belowFilters] Leave room for filters above a fixed-height panel.
 * @param {boolean} [props.fitContent] Grow with content instead of an inner scrollbar.
 */
export function MethodPanel({ tabs, active, onChange, children, belowFilters = false, fitContent = false }) {
  const select = (id) => {
    onChange(id);
    queueMicrotask(() => document.getElementById(`guide-tab-${id}`)?.focus());
  };

  const onKeyDown = (event) => {
    const index = tabs.findIndex((tab) => tab.id === active);
    if (index < 0) return;
    if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return;
    event.preventDefault();
    const step = event.key === 'ArrowRight' ? 1 : -1;
    const next = tabs[(index + step + tabs.length) % tabs.length];
    select(next.id);
  };

  return (
    <div className={`mx-auto flex max-w-6xl flex-col rounded-[2rem] border border-white/10 bg-slate-900/40 shadow-2xl backdrop-blur-xl ${fitContent ? 'mt-4 h-auto overflow-visible' : belowFilters ? 'mt-4 h-[calc(100vh-300px)] overflow-hidden' : 'mt-8 h-[calc(100vh-220px)] overflow-hidden'}`}>
      <div role="tablist" aria-label="Explanation" onKeyDown={onKeyDown} className="flex shrink-0 border-b border-white/10">
        {tabs.map((tab) => {
          const selected = tab.id === active;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              id={`guide-tab-${tab.id}`}
              aria-selected={selected}
              aria-controls="guide-method-panel"
              tabIndex={selected ? 0 : -1}
              onClick={() => onChange(tab.id)}
              className={`min-h-14 flex-1 border-b-2 px-4 py-3 text-center text-sm font-semibold leading-snug focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-blue-400 ${
                selected
                  ? 'border-blue-400 bg-blue-500/10 text-white'
                  : 'border-transparent text-slate-400 hover:bg-white/5 hover:text-white'
              }`}
            >
              {tab.label}
            </button>
          );
        })}
      </div>
      <div
        role="tabpanel"
        id="guide-method-panel"
        aria-labelledby={`guide-tab-${active}`}
        className={fitContent ? 'p-6 sm:p-8' : 'min-h-0 flex-1 overflow-y-auto p-6 sm:p-8'}
      >
        <div className="space-y-4 text-base leading-relaxed text-slate-200">{children}</div>
      </div>
    </div>
  );
}

/** Full-height loading or error placeholder for guide pages. */
export function GuideState({ label, error = false }) {
  return (
    <div className="mt-8 flex h-[50vh] flex-col items-center justify-center rounded-[2rem] border border-dashed border-white/10 bg-slate-900/20 px-6 text-center">
      {error ? null : <RefreshCcw className="mb-5 animate-spin text-blue-400" size={32} />}
      <p className={`max-w-md text-base ${error ? 'text-amber-200' : 'text-slate-300'}`}>{label}</p>
    </div>
  );
}

/** Ranked driver bars with direction labels. */
export function ForceList({ items }) {
  if (!items?.length) return null;
  return (
    <ul className="space-y-4">
      {items.map((item) => {
        const width = Math.max(8, Math.round((item.share || 0) * 100));
        const bar =
          item.direction === 'supports'
            ? 'bg-emerald-400'
            : item.direction === 'against'
              ? 'bg-rose-400'
              : item.direction === 'focus'
                ? 'bg-blue-400'
                : 'bg-slate-400';
        return (
          <li key={item.label}>
            <div className="mb-1 flex items-baseline justify-between gap-4">
              <span className="font-semibold text-white">{item.label}</span>
              {item.value_label ? <span className="text-sm font-medium text-slate-200">{item.value_label}</span> : null}
            </div>
            <p className="mb-1 text-sm text-slate-300">{item.direction_label}</p>
            <div className="h-2.5 overflow-hidden rounded-full bg-slate-950" aria-hidden>
              <div className={`h-full rounded-full ${bar}`} style={{ width: `${width}%` }} />
            </div>
            {item.certainty_label ? <p className="mt-1 text-sm text-slate-400">{item.certainty_label}</p> : null}
          </li>
        );
      })}
    </ul>
  );
}

const TONE_TEXT = {
  helps: 'text-emerald-300',
  hurts: 'text-rose-300',
  neutral: 'text-slate-200',
};

/** The supplier columns trade places, so a helpful change toward the old right column now points the other way. */
function oppositeTone(tone) {
  if (tone === 'helps') return 'hurts';
  if (tone === 'hurts') return 'helps';
  return tone;
}

/** Flip a signed delta so it still reads as the right column minus the left. */
function flipSignedChange(change) {
  if (typeof change !== 'string' || change.length === 0) return change;
  if (change.startsWith('+')) return `−${change.slice(1)}`;
  if (change.startsWith('−') || change.startsWith('-')) return `+${change.slice(1)}`;
  return change;
}

/** Comparison table for What-if deltas between two suppliers. */
export function DeltaTable({ rows, currentLabel = 'Now', alternativeLabel = 'Alternative' }) {
  if (!rows?.length) return null;
  const groups = [];
  for (const row of rows) {
    const last = groups[groups.length - 1];
    if (!last || last.name !== row.group) groups.push({ name: row.group, rows: [row] });
    else last.rows.push(row);
  }
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[36rem] border-separate border-spacing-0 text-left text-sm">
        <caption className="sr-only">What changes between the two suppliers</caption>
        <thead>
          <tr className="text-slate-400">
            <th scope="col" className="px-3 py-2 font-medium">What changes</th>
            <th scope="col" className="px-3 py-2 font-medium">{alternativeLabel}</th>
            <th scope="col" className="px-3 py-2 font-medium">{currentLabel}</th>
            <th scope="col" className="px-3 py-2 font-medium">Difference</th>
          </tr>
        </thead>
        <tbody>
          {groups.map((group) => (
            <Fragment key={group.name || "details"}>
              {group.name ? (
                <tr>
                  <th colSpan={4} scope="colgroup" className="px-3 pb-1 pt-4 text-left text-xs font-semibold uppercase tracking-wide text-slate-500">
                    {group.name}
                  </th>
                </tr>
              ) : null}
              {group.rows.map((row) => (
                <tr key={`${group.name}-${row.label}`} className="border-t border-white/5">
                  <th scope="row" className="px-3 py-2 font-medium text-white">{row.label}</th>
                  <td className={`px-3 py-2 ${row.tone === 'helps' ? 'font-semibold text-emerald-300' : 'text-slate-300'}`}>{row.alternative}</td>
                  <td className={`px-3 py-2 ${row.tone === 'hurts' ? 'font-semibold text-emerald-300' : 'text-slate-300'}`}>{row.current}</td>
                  <td className={`px-3 py-2 font-semibold ${TONE_TEXT[oppositeTone(row.tone)] || TONE_TEXT.neutral}`}>
                    {flipSignedChange(row.change)}
                  </td>
                </tr>
              ))}
            </Fragment>
          ))}
        </tbody>
      </table>
    </div>
  );
}
