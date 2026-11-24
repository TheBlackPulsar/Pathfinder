import { Check, RefreshCcw, Save } from 'lucide-react';

/**
 * YAML editor for compliance rules. Applying the config retrains the models.
 * @param {object} props
 * @param {boolean} props.isValidYaml
 * @param {() => Promise<void>} props.handleReset
 * @param {string} props.complianceYaml
 * @param {(value: string) => void} props.handleConfigChange
 * @param {boolean} props.isSaving
 * @param {(options?: {requiresRetraining?: boolean}) => Promise<void>} props.handleSave
 */
export default function ComplianceEditor({
  isValidYaml,
  handleReset,
  complianceYaml,
  handleConfigChange,
  isSaving,
  handleSave,
}) {
  return (
    <div className="md:col-span-2 bg-slate-900/40 p-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 backdrop-blur-md">
      <div className="flex justify-between items-center mb-6">
        <div className="flex items-center gap-6">
          <div className="flex items-center gap-3">
            <div className="p-2 bg-blue-500/10 rounded-lg border border-blue-500/20">
              <Check size={20} className="text-blue-400" />
            </div>
            <h3 className="text-xl font-bold text-white tracking-tight">Compliance Rule Config</h3>
          </div>
          <div className={`px-3 py-1 rounded-full text-[10px] font-mono uppercase tracking-tighter border ${isValidYaml ? 'border-emerald-500/30 text-emerald-400 bg-emerald-500/10' : 'border-rose-500/30 text-rose-400 bg-rose-500/10'}`}>
            {isValidYaml ? 'Config Valid' : 'Config Invalid'}
          </div>
        </div>
        <button
          onClick={async () => {
            await handleReset();
          }}
          className="p-3 rounded-xl bg-slate-800 text-slate-400 hover:text-white border border-white/5 hover:bg-slate-700 transition-all flex items-center gap-2"
          title="Reset to Defaults"
        >
          <RefreshCcw size={16} />
        </button>
      </div>
      <div className="relative group">
        <textarea
          value={complianceYaml}
          onChange={(event) => handleConfigChange(event.target.value)}
          spellCheck="false"
          className="w-full h-64 bg-black/60 border border-white/5 rounded-2xl p-6 text-blue-300 font-mono text-sm focus:outline-none focus:ring-2 focus:ring-blue-500/30 focus:border-blue-500/40 transition-all resize-none shadow-inner"
        />
      </div>
      <div className="flex gap-4 mt-6">
        {/* Compliance rule changes alter labels, so Apply Config triggers a retrain. */}
        <button
          onClick={() => handleSave({ requiresRetraining: true })}
          disabled={!isValidYaml || isSaving}
          className={`flex-1 flex items-center justify-center gap-3 px-6 py-4 rounded-2xl font-black transition-all duration-300 ${!isValidYaml ? 'opacity-50 cursor-not-allowed bg-slate-800' : 'bg-blue-600/20 hover:bg-blue-600 text-blue-400 hover:text-white border border-blue-500/20 active:scale-95'}`}
        >
          <Save size={18} />
          <span className="uppercase tracking-widest text-[10px]">Apply Config</span>
        </button>
      </div>
    </div>
  );
}
