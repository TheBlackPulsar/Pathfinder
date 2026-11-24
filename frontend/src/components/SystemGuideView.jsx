import { useEffect, useState } from 'react';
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

function PatternList({ rules }) {
  if (!rules?.rows?.length) return null;

  return (
    <ul className="space-y-3">
      {rules.rows.map((row, index) => (
        <li
          key={`${row.outcome}-${index}`}
          className={`rounded-2xl border px-4 py-3 text-sm leading-relaxed ${
            row.tone === 'helps'
              ? 'border-emerald-500/30 bg-emerald-500/5 text-emerald-100'
              : 'border-rose-500/30 bg-rose-500/5 text-rose-100'
          }`}
        >
          {row.sentence}
        </li>
      ))}
    </ul>
  );
}

function PrototypeCard({ card, chain = false }) {
  const showTitle = card.title && card.title !== card.role_label;
  return (
    <article className={`flex h-full flex-col rounded-[1.5rem] border p-4 ${
      card.role === 'positive' ? 'border-emerald-500/30 bg-emerald-500/5'
      : card.role === 'borderline' ? 'border-amber-500/30 bg-amber-500/5'
      : card.role === 'negative' ? 'border-rose-500/30 bg-rose-500/5'
      : 'border-white/10 bg-slate-950/40'
    }`}>
      <div className="mb-1 flex items-center justify-between gap-3">
        {showTitle ? <h3 className={`${chain ? 'text-lg' : 'text-base'} font-semibold capitalize text-white`}>{card.title}</h3> : <span />}
        <StatusLamp tone={card.lamp} label={card.lamp_label} />
      </div>
      {card.subtitle ? <p className="mb-2 text-sm text-slate-400">{card.subtitle}</p> : <div className="mb-2" />}
      <p className="mb-3 text-sm leading-snug text-slate-300">{card.sentence}</p>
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
        <dl className="grid grid-cols-2 gap-x-3 gap-y-1 text-sm">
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

/**
 * Decision Patterns page: global drivers, common rules and typical cases.
 * @param {object} props
 * @param {number[]} [props.partIds]
 * @param {Record<number, string>} [props.partLabels]
 */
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
        title="Decision Patterns"
        icon={<Compass size={22} className="text-blue-400" aria-hidden />}
      />
      <div className="mx-auto mt-2 flex max-w-6xl flex-wrap gap-2 rounded-4xl border border-white/10 bg-slate-900/40 px-6 py-4 shadow-2xl ring-1 ring-white/5" role="group" aria-label="Choose what to explain">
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

      {waitingForMaterials && <GuideState label="Open the dashboard once so the materials can be listed here." />}
      {!waitingForMaterials && query.isFetching && !query.data && <GuideState label="Comparing suppliers so the usual patterns can be shown." />}
      {query.isError && <GuideState error label="The overview could not be prepared. Check that the backend is running, then open this page again." />}
      {query.data?.error && <GuideState error label={query.data.error} />}

      {/* Typical Cases uses fitContent so the tab panel has no inner scrollbar. */}
      {query.data && !query.data.error && (
        <MethodPanel
          belowFilters
          fitContent={method === 'typical'}
          tabs={[
            { id: 'shifts', label: 'Global Drivers' },
            { id: 'patterns', label: 'Common rules' },
            { id: 'typical', label: isChain ? 'Typical Chain' : 'Typical cases' },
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
              <PatternList rules={rules} />
              {rules?.agreement && <p className="text-sm text-slate-400">{rules.agreement}</p>}
            </>
          )}

          {method === 'typical' && (
            <>
              {prototypes.length === 0 && <p>No typical examples could be picked from the current data.</p>}
              <div className="grid items-stretch gap-4 lg:grid-cols-3">
                {prototypes.map((card) => (
                  <div key={`${card.role_label}-${card.title}-${card.subtitle}`} className="flex flex-col">
                    <p className="mb-2 text-sm font-semibold text-white">{card.role_label}</p>
                    <PrototypeCard card={card} chain={isChain} />
                  </div>
                ))}
              </div>
            </>
          )}
        </MethodPanel>
      )}
    </div>
  );
}
