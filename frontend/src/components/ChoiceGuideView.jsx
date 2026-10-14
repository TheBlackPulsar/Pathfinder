import { useEffect, useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Lightbulb } from 'lucide-react';

import { GUIDE_LOCAL_STALE_MS, buildGuideChain, fetchGuideLocal, guideLocalCacheKey } from '../lib/backendApi';
import { DeltaTable, ForceList, GuideHeader, GuideState, MethodPanel, StatusLamp } from './guide/GuideChrome';

export default function ChoiceGuideView({ candidatesByPart = {}, userSelection = {} }) {
  const chain = useMemo(
    () => buildGuideChain(candidatesByPart, userSelection),
    [candidatesByPart, userSelection],
  );
  const expectedParts = Object.keys(candidatesByPart).length;
  const chainKey = guideLocalCacheKey(chain);
  const ready = expectedParts > 0 && chain.length === expectedParts;

  const query = useQuery({
    queryKey: ['guide-local', chainKey],
    queryFn: () => fetchGuideLocal(chain, candidatesByPart),
    enabled: ready,
    staleTime: GUIDE_LOCAL_STALE_MS,
  });

  const [method, setMethod] = useState('change');
  const [focusPart, setFocusPart] = useState(null);
  useEffect(() => {
    if (query.data?.focus_part_id) setFocusPart(query.data.focus_part_id);
  }, [query.data?.focus_part_id, chainKey]);

  const activePart = focusPart ?? query.data?.focus_part_id;
  const forces = query.data?.forces_by_part?.[String(activePart)];
  const weakParts = query.data?.weak_link?.parts || [];

  return (
    <div className="animate-in fade-in duration-700">
      <GuideHeader
        title="Your choice"
        icon={<Lightbulb size={22} className="text-blue-400" aria-hidden />}
      />

      {!ready && <GuideState label="Choose a supplier for every material on the dashboard. This page explains that chain." />}
      {ready && query.isPending && <GuideState label="Reading your chain and comparing the listed suppliers." />}
      {ready && query.isError && <GuideState error label="The explanation could not be prepared. Check that the backend is running, then open this page again." />}
      {ready && query.data?.error && <GuideState error label={query.data.error} />}

      {ready && query.data && !query.data.error && (
        <MethodPanel
          tabs={[
            { id: 'change', label: 'What would need to change?' },
            { id: 'supplier', label: 'Why does this supplier look like this?' },
            { id: 'material', label: 'Which material carries the chain?' },
          ]}
          active={method}
          onChange={setMethod}
        >
          {method === 'change' && (
            <>
              <p>{query.data.counterfactual?.narrative}</p>
              <DeltaTable
                rows={query.data.counterfactual?.rows}
                currentLabel={query.data.counterfactual?.from_name || 'Now'}
                alternativeLabel={query.data.counterfactual?.to_name || 'Alternative'}
              />
            </>
          )}

          {method === 'supplier' && (
            <>
              <div className="flex flex-wrap gap-2" role="group" aria-label="Choose a material">
                {weakParts.map((part) => {
                  const selected = part.part_id === activePart;
                  return (
                    <button
                      key={part.part_id}
                      type="button"
                      onClick={() => setFocusPart(part.part_id)}
                      className={`min-h-11 rounded-full border px-4 py-2 text-sm font-semibold capitalize focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-400 ${
                        selected
                          ? 'border-blue-400/50 bg-blue-500/20 text-white'
                          : 'border-white/10 bg-slate-950/40 text-slate-300 hover:text-white'
                      }`}
                      aria-pressed={selected}
                    >
                      {part.part_name}
                    </button>
                  );
                })}
              </div>
              {forces && (
                <>
                  <div className="flex flex-wrap items-center gap-3">
                    <StatusLamp tone={forces.lamp} label={forces.lamp_label} />
                    <p className="text-sm text-slate-400">
                      {forces.supplier_name} · score {forces.probability_label}
                    </p>
                  </div>
                  <p>{forces.sentence}</p>
                  <ForceList items={forces.items} />
                  <p className="text-sm text-slate-400">
                    Longer bars matter more for this supplier than for similar suppliers. A steady reading keeps the same direction when the comparison is repeated.
                  </p>
                </>
              )}
            </>
          )}

          {method === 'material' && (
            <>
              <p>{query.data.weak_link?.sentence}</p>
              <ul className="space-y-3">
                {weakParts.map((part) => {
                  const width = Math.min(100, Math.round((Math.abs(part.points) / 5) * 100));
                  const bar = part.effect === 'short' ? 'bg-rose-400' : part.effect === 'stronger' ? 'bg-sky-400' : 'bg-slate-500';
                  const labelTone = part.effect === 'short' ? 'text-rose-300' : part.effect === 'stronger' ? 'text-sky-300' : 'text-slate-300';
                  return (
                    <li
                      key={part.part_id}
                      className={`rounded-2xl border px-4 py-3 ${part.highlight ? 'border-blue-400/40 bg-blue-500/10' : 'border-white/5 bg-slate-950/30'}`}
                    >
                      <div className="mb-1 flex items-baseline justify-between gap-4">
                        <span className="font-semibold capitalize text-white">
                          {part.part_name}
                          <span className="ml-2 font-normal text-slate-400">{part.supplier_name}</span>
                        </span>
                        <span className={`text-sm font-semibold ${labelTone}`}>{part.effect_label}</span>
                      </div>
                      <div className="h-2.5 overflow-hidden rounded-full bg-slate-950" aria-hidden>
                        <div className={`h-full rounded-full ${bar}`} style={{ width: `${Math.max(width, part.points === 0 ? 0 : 2)}%` }} />
                      </div>
                    </li>
                  );
                })}
              </ul>
            </>
          )}
        </MethodPanel>
      )}
    </div>
  );
}
