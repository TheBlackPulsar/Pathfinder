import { Package, Save } from 'lucide-react';

/**
 * Per-part order quantity editor. Saving quantities does not retrain the models.
 * @param {object} props
 * @param {number} props.wizardStep
 * @param {number} props.totalSteps
 * @param {string} props.currentPartName
 * @param {object} props.settings
 * @param {import('react').Dispatch<import('react').SetStateAction<object>>} props.setSettings
 * @param {string} props.currentPartId
 * @param {boolean} props.isLastStep
 * @param {import('react').Dispatch<import('react').SetStateAction<number>>} props.setWizardStep
 * @param {boolean} props.isSaving
 * @param {(options?: {requiresRetraining?: boolean}) => Promise<void>} props.handleSave
 */
export default function QuantityWizard({
  wizardStep,
  totalSteps,
  currentPartName,
  settings,
  setSettings,
  currentPartId,
  isLastStep,
  setWizardStep,
  isSaving,
  handleSave,
}) {
  return (
    <div className="bg-slate-900/40 p-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 backdrop-blur-md flex flex-col justify-between">
      <div>
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-3">
            <div className="p-2 bg-blue-500/10 rounded-lg border border-blue-500/20">
              <Package size={20} className="text-blue-400" />
            </div>
            <h3 className="text-xl font-bold text-white tracking-tight">Order Quantity</h3>
          </div>
          {totalSteps > 0 && (
            <span className="text-[10px] font-mono text-slate-500 bg-slate-800/50 px-2 py-1 rounded-md border border-white/5">
              {wizardStep + 1} / {totalSteps}
            </span>
          )}
        </div>
        <p className="text-xs text-slate-500 font-mono uppercase tracking-widest leading-relaxed mb-4">
          Adjusts the scouts order quantity.
        </p>
        <div className="flex w-full items-center bg-black/40 border border-white/10 rounded-xl overflow-hidden focus-within:ring-2 focus-within:ring-blue-500/40 focus-within:border-blue-500/50 transition-all duration-200">
          <div className="bg-white/5 px-4 py-3 border-r border-white/10">
            <span className="text-blue-400 font-mono text-xl whitespace-nowrap font-bold">
              {currentPartName} =
            </span>
          </div>
          <input
            type="number"
            min="0"
            value={settings?.inventory_settings?.part_specific_quantities[currentPartId] || 0}
            onChange={(event) => {
              const val = Math.max(0, parseInt(event.target.value) || 0);
              setSettings((prev) => ({
                ...prev,
                inventory_settings: {
                  ...prev.inventory_settings,
                  part_specific_quantities: {
                    ...prev.inventory_settings.part_specific_quantities,
                    [currentPartId]: val,
                  },
                },
              }));
            }}
            className="flex-1 bg-transparent px-4 py-3 text-blue-400 font-mono text-xl focus:outline-none"
          />
        </div>
      </div>
      <div className="flex gap-2 mt-2">
        {wizardStep > 0 && (
          <button
            onClick={() => setWizardStep((prev) => prev - 1)}
            className="px-6 py-4 rounded-2xl bg-slate-800 text-slate-400 hover:text-white border border-white/5 transition-all"
          >
            Back
          </button>
        )}
        <button
          onClick={() => {
            // Quantity-only saves do not need a retrain.
            if (isLastStep || totalSteps === 0) {
              handleSave({ requiresRetraining: false });
            } else {
              setWizardStep((prev) => prev + 1);
            }
          }}
          disabled={isSaving}
          className={`flex-1 relative flex items-center justify-center gap-3 px-6 py-4 rounded-2xl font-black transition-all duration-300 ${isSaving ? 'bg-slate-800 text-slate-500' : 'bg-blue-600/10 hover:bg-blue-600 text-blue-400 hover:text-white border border-blue-500/20 active:scale-95'}`}
        >
          <Save size={18} />
          <span className="uppercase tracking-widest text-[10px]">
            {isSaving ? 'Saving...' : (isLastStep || totalSteps === 0 ? 'Save All' : 'Next Part')}
          </span>
        </button>
      </div>
    </div>
  );
}
