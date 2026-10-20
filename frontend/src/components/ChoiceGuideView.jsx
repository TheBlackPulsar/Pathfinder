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
            { id: 'material', label: 'Which choices miss the recommended supplier?' },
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
                    <p className="text-sm text-slate-300">{forces.supplier_name}</p>
                  </div>
                  <p>{forces.sentence}</p>
                  <ForceList items={forces.items} />
                  <p className="text-sm text-slate-400">
                    The longer the bar, the more it matters.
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
                  const top = part.effect === 'on';
                  return (
                    <li
                      key={part.part_id}
                      className={`rounded-2xl border px-4 py-3 ${part.highlight ? 'border-blue-400/40 bg-blue-500/10' : 'border-white/5 bg-slate-950/30'}`}
                    >
                      <div className="flex items-start justify-between gap-4">
                        <div>
                          <p className="font-semibold capitalize text-white">{part.part_name}</p>
                          <p className="text-sm text-slate-300">{part.supplier_name}</p>
                        </div>
                        <StatusLamp tone={top ? 'clear' : 'unlikely'} label={part.effect_label || (top ? 'Recommended supplier' : 'Not the recommended supplier')} />
                      </div>
                      {!top && <p className="mt-2 text-sm text-slate-200">Recommended supplier: {part.alternative_name}</p>}
                      {!top && part.reason && <p className="mt-1 text-sm text-slate-400">{part.reason}</p>}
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
