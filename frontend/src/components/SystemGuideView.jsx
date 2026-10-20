import { useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Compass } from 'lucide-react';

import { GUIDE_GLOBAL_STALE_MS, fetchGuideGlobal } from '../lib/backendApi';
import { ForceList, GuideHeader, GuideState, MethodPanel, StatusLamp } from './guide/GuideChrome';

function OptionButton({ selected, onClick, children }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={selected}
      className={`min-h-11 rounded-full border px-4 py-2 text-sm font-semibold capitalize focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-400 ${
        selected
          ? 'border-blue-400/50 bg-blue-500/20 text-white'
          : 'border-white/10 bg-slate-950/40 text-slate-300 hover:text-white'
      }`}
    >
      {children}
    </button>
  );
}

function PatternTable({ rules }) {
  const scroller = useRef(null);
  const [cutOff, setCutOff] = useState(false);

  useEffect(() => {
    const node = scroller.current;
    if (!node) return undefined;
    const measure = () => setCutOff(node.scrollWidth > node.clientWidth + 1);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => observer.disconnect();
  }, [rules]);

  if (!rules?.rows?.length) return null;

  return (
    <>
      {cutOff && <p className="text-sm text-slate-400">Scroll the table sideways if a column is cut off.</p>}
      <div ref={scroller} className="overflow-x-auto">
        <table className="w-full min-w-[40rem] border-separate border-spacing-0 text-left text-sm">
          <caption className="sr-only">Common decision patterns</caption>
          <thead>
            <tr className="text-slate-400">
              <th scope="col" className="px-3 py-2 font-medium">Result</th>
              {rules.columns.map((column) => (
                <th key={column} scope="col" className="px-3 py-2 font-medium">{column}</th>
              ))}
              <th scope="col" className="px-3 py-2 font-medium">How often</th>
            </tr>
          </thead>
          <tbody>
            {rules.rows.map((row, index) => (
              <tr key={`${row.outcome}-${index}`} className="align-top">
                <th scope="row" className={`px-3 py-3 font-semibold ${row.tone === 'helps' ? 'text-emerald-200' : 'text-rose-200'}`}>
                  {row.outcome}
                </th>
                {rules.columns.map((column) => (
                  <td key={column} className="px-3 py-3 text-slate-200">
                    {row.cells?.[column] || '—'}
                  </td>
                ))}
                <td className="px-3 py-3 text-slate-300">
                  <div className="mb-1 h-2 overflow-hidden rounded-full bg-slate-950" aria-hidden>
                    <div className="h-full rounded-full bg-blue-400" style={{ width: `${Math.round((row.coverage || 0) * 100)}%` }} />
                  </div>
                  {row.coverage_label}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function PrototypeCard({ card, chain = false }) {
  return (
    <article className={`flex flex-col rounded-[1.5rem] border p-5 ${
      card.role === 'positive' ? 'border-emerald-500/30 bg-emerald-500/5'
      : card.role === 'borderline' ? 'border-amber-500/30 bg-amber-500/5'
      : card.role === 'negative' ? 'border-rose-500/30 bg-rose-500/5'
      : 'border-white/10 bg-slate-950/40'
    }`}>
      <div className="mb-3 flex items-start justify-between gap-3">
        <div>
          <p className="text-sm text-slate-400">{card.role_label}</p>
          <h3 className={`${chain ? 'text-lg' : 'text-base'} font-semibold capitalize text-white`}>{card.title}</h3>
          {card.subtitle && <p className="text-sm text-slate-400">{card.subtitle}</p>}
        </div>
        <StatusLamp tone={card.lamp} label={card.lamp_label} />
      </div>
      <p className="mb-4 text-sm leading-relaxed text-slate-300">{card.sentence}</p>
      {chain ? (
        <ul className="space-y-1 text-sm">
          {(card.members || []).map((member) => (
            <li key={`${member.part_name}-${member.supplier_name}`} className="flex justify-between gap-3 border-b border-white/5 py-1">
              <span className="capitalize text-slate-400">{member.part_name}</span>
              <span className="text-right text-slate-100">{member.supplier_name}</span>
            </li>
          ))}
        </ul>
      ) : (
        <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-sm">
          {(card.facts || []).map((fact) => (
            <div key={fact.label}>
              <dt className="text-slate-400">{fact.label}</dt>
              <dd className="font-medium text-white">{fact.value}</dd>
            </div>
          ))}
        </dl>
      )}
    </article>
  );
}

export default function SystemGuideView({ partIds = [], partLabels = {} }) {
  const [method, setMethod] = useState('shifts');
  const [scope, setScope] = useState('part');
  const [partId, setPartId] = useState(partIds[0] || 1);

  useEffect(() => {
    if (partIds.length > 0 && !partIds.includes(partId)) setPartId(partIds[0]);
  }, [partIds, partId]);

  const query = useQuery({
    queryKey: ['guide-global', scope, scope === 'chain' ? 0 : partId],
    queryFn: () => fetchGuideGlobal(scope, partId),
    enabled: scope === 'chain' || partIds.length > 0,
    staleTime: GUIDE_GLOBAL_STALE_MS,
  });

  const rules = query.data?.rules;
  const prototypes = query.data?.prototypes || [];
  const isChain = scope === 'chain';
  const waitingForMaterials = scope === 'part' && partIds.length === 0;

  return (
    <div className="animate-in fade-in duration-700">
      <GuideHeader
        title="How it decides"
        icon={<Compass size={22} className="text-blue-400" aria-hidden />}
      >
        <div className="flex max-w-xl flex-wrap justify-end gap-2" role="group" aria-label="Choose what to explain">
          {partIds.map((id) => (
            <OptionButton
              key={id}
              selected={scope === 'part' && partId === id}
              onClick={() => {
                setScope('part');
                setPartId(id);
              }}
            >
              {partLabels[id] || `Material ${id}`}
            </OptionButton>
          ))}
          <OptionButton selected={scope === 'chain'} onClick={() => setScope('chain')}>
            Full chain
          </OptionButton>
        </div>
      </GuideHeader>

      {waitingForMaterials && <GuideState label="Open the dashboard once so the materials can be listed here." />}
      {!waitingForMaterials && query.isFetching && !query.data && <GuideState label="Comparing suppliers so the usual patterns can be shown." />}
      {query.isError && <GuideState error label="The overview could not be prepared. Check that the backend is running, then open this page again." />}
      {query.data?.error && <GuideState error label={query.data.error} />}

      {query.data && !query.data.error && (
        <MethodPanel
          tabs={[
            { id: 'shifts', label: 'What usually shifts the result?' },
            { id: 'patterns', label: 'Which patterns come up often?' },
            { id: 'typical', label: isChain ? 'What does a typical chain look like?' : 'What does a typical supplier look like?' },
          ]}
          active={method}
          onChange={setMethod}
        >
          {method === 'shifts' && (
            <>
              <p>{query.data.forces?.sentence}</p>
              <ForceList items={query.data.forces?.items} />
              <p className="text-sm text-slate-400">The longer the bar, the more it matters.</p>
            </>
          )}

          {method === 'patterns' && (
            <>
              {rules?.sentence ? <p>{rules.sentence}</p> : null}
              <PatternTable rules={rules} />
              {rules?.agreement && <p className="text-sm text-slate-400">{rules.agreement}</p>}
            </>
          )}

          {method === 'typical' && (
            <>
              {prototypes.length === 0 && <p>No typical examples could be picked from the current data.</p>}
              <div className="grid gap-4 lg:grid-cols-3">
                {prototypes.map((card) => (
                  <PrototypeCard key={`${card.role_label}-${card.title}-${card.subtitle}`} card={card} chain={isChain} />
                ))}
              </div>
            </>
          )}
        </MethodPanel>
      )}
    </div>
  );
}
