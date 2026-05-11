// YAML/compliance editor, data generation/upload, train — delegates mutations to App callbacks.
import React from 'react';
import { 
  Binary, Package, RefreshCcw, Loader2, Zap, Save, Check, Cpu, 
  Wrench, Upload
} from 'lucide-react';

const SettingsView = ({
  data,
  API_BASE,
  settings,
  setSettings, 
  isGenerating, 
  handleGenerateData, 
  isUploading, 
  handleFileUpload, 
  orderQuantity, 
  setOrderQuantity, 
  handleSaveSettings, 
  isSaving, 
  showSuccess,
  isTraining,
  trainingProgress = 0,
  handleTrainModel,
  generationProgress = 0,
  complianceYaml,
  setComplianceYaml={setComplianceYaml},
  handleConfigChange,
  isValidYaml,
  handleSave,
  isExpertMode,
  handleReset
}) => {
  const [wizardStep, setWizardStep] = React.useState(0);
  
  const partIds = React.useMemo(() => {
    return settings?.inventory_settings?.part_specific_quantities 
      ? Object.keys(settings.inventory_settings.part_specific_quantities) 
      : [];
  }, [settings?.inventory_settings?.part_specific_quantities]);
  
  const currentPartId = partIds[wizardStep];
  const totalSteps = partIds.length;
  const isLastStep = wizardStep === totalSteps - 1;
  
  const currentPartName = React.useMemo(() => {
    const partData = data[currentPartId]?.[0]; 
    return partData ? partData.part_name : `part_${currentPartId}`;
  }, [currentPartId, data]);

  const showBusyOverlay = isGenerating || isTraining;
  const busyLabel = isTraining ? "Training model..." : "Generating dataset...";
  const busyProgress = isTraining ? trainingProgress : generationProgress;

  return (
    <div className="animate-in fade-in zoom-in-95 duration-1000 relative">
      {showBusyOverlay && (
        <div className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-sm flex items-center justify-center px-6">
          <div className="w-full max-w-xl bg-slate-900/80 border border-white/10 rounded-3xl p-8 shadow-2xl">
            <div className="flex items-center gap-3 mb-4">
              <Loader2 className="animate-spin text-blue-400" size={20} />
              <h3 className="text-white font-bold tracking-wide uppercase text-xs">{busyLabel}</h3>
            </div>

            <div className="h-3 bg-slate-800 rounded-full overflow-hidden border border-white/5">
              <div
                className="h-full bg-blue-500 transition-all duration-300"
                style={{ width: `${Math.max(5, busyProgress)}%` }}
              />
            </div>
            <div className="mt-3 text-right text-[10px] font-mono uppercase tracking-widest text-slate-400">
              {Math.round(busyProgress)}%
            </div>
          </div>
        </div>
      )}
      
      <div className="animate-in fade-in duration-700">
        <div className="sticky top-0 z-40 pb-4 pt-0 -mt-6 bg-slate-950/80 backdrop-blur-md">
          <div className="flex justify-between items-center bg-slate-900/40 py-3 px-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 max-w-6xl mx-auto min-h-20">
            <div className="space-y-1">
              <h1 className="text-3xl font-black italic tracking-tighter uppercase leading-none text-white flex items-center gap-4">
                <Wrench size={20} className="text-blue-400" />
                Settings
              </h1>
            </div>
          </div>
        </div>
      </div>

      <div className="max-w-6xl mx-auto px-6 mt-8">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6 pb-20">
          
          <div className="bg-slate-900/40 p-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 backdrop-blur-md flex flex-col justify-between">
            <div>
              <div className="flex items-center gap-3 mb-4">
                <div className="p-2 bg-blue-500/10 rounded-lg border border-blue-500/20">
                  <Binary size={20} className="text-blue-400" />
                </div>
                <h3 className="text-xl font-bold text-white tracking-tight">Data Generation</h3>
              </div>
              <p className="text-xs text-slate-500 font-mono uppercase tracking-widest leading-relaxed mb-8">
                Generates a new synthetic Pathfinder Dataset and replaces the old one.
              </p>
            </div>
            <button
              onClick={handleGenerateData}
              disabled={isGenerating}
              className={`relative flex items-center justify-center gap-3 px-6 py-4 rounded-2xl font-black transition-all duration-300 ${isGenerating ? 'bg-slate-800 text-slate-500' : 'bg-blue-600/10 hover:bg-blue-600 text-blue-400 hover:text-white border border-blue-500/20 active:scale-95 group'}`}
            >
              {isGenerating ? <Loader2 className="animate-spin" size={18} /> : <RefreshCcw size={18} className="group-hover:rotate-180 transition-transform duration-700" />}
              <span className="uppercase tracking-widest text-[10px]">{isGenerating ? 'Generating...' : 'Generate Dataset'}</span>
            </button>
            {isGenerating && (
              <div className="mt-4">
                <div className="h-2 bg-slate-800 rounded-full overflow-hidden border border-white/5">
                  <div className="h-full bg-blue-500 transition-all duration-300" style={{ width: `${Math.max(5, generationProgress)}%` }} />
                </div>
              </div>
            )}
          </div>

          <div className="bg-slate-900/40 p-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 backdrop-blur-md flex flex-col justify-between">
            <div>
              <div className="flex items-center gap-3 mb-4">
                <div className="p-2 bg-blue-500/10 rounded-lg border border-blue-500/20">
                  <Zap size={20} className="text-blue-400" />
                </div>
                <h3 className="text-xl font-bold text-white tracking-tight">Import CSV</h3>
              </div>
              <p className="text-xs text-slate-500 font-mono uppercase tracking-widest leading-relaxed mb-8">
                Overwrites the local .csv with an uploaded file.
              </p>
            </div>
            <label className={`relative flex items-center justify-center gap-3 px-6 py-4 rounded-2xl font-black transition-all duration-300 cursor-pointer ${isUploading ? 'bg-slate-800 text-slate-500' : 'bg-blue-600/10 hover:bg-blue-600 text-blue-400 hover:text-white border border-blue-500/20 active:scale-95 group'}`}>
              <input type="file" className="hidden" accept=".csv" onChange={handleFileUpload} disabled={isUploading} />
              {isUploading ? <Loader2 className="animate-spin" size={18} /> : <Upload size={18} />}
              <span className="uppercase tracking-widest text-[10px]">{isUploading ? 'Uploadiing File...' : 'Upload CSV'}</span>
            </label>
          </div>

          <div className="bg-slate-900/40 p-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 backdrop-blur-md flex flex-col justify-between">
            <div>
              <div className="flex items-center gap-3 mb-4">
                <div className="p-2 bg-blue-500/10 rounded-lg border border-blue-500/20">
                  <Cpu size={20} className="text-blue-400" />
                </div>
                <h3 className="text-xl font-bold text-white tracking-tight">AI Training</h3>
              </div>
              <p className="text-xs text-slate-500 font-mono uppercase tracking-widest leading-relaxed mb-8">
                Trains the RF-Models based on the current available CSV-Data.
              </p>
            </div>
            <button
              onClick={handleTrainModel}
              disabled={isTraining}
              className={`relative flex items-center justify-center gap-3 px-6 py-4 rounded-2xl font-black transition-all duration-300 overflow-hidden ${isTraining ? 'bg-slate-800 text-slate-500 cursor-wait' : 'bg-blue-600/10 hover:bg-blue-600 text-blue-400 hover:text-white border border-blue-500/20 shadow-lg shadow-blue-900/20 active:scale-95 group'}`}
            >
              {isTraining ? <Loader2 className="animate-spin" size={18} /> : <Cpu size={18} className="group-hover:scale-110 transition-transform" />}
              <span className="uppercase tracking-widest text-[10px]">{isTraining ? 'Training...' : 'Train Models'}</span>
            </button>
            {isTraining && (
              <div className="mt-4">
                <div className="h-2 bg-slate-800 rounded-full overflow-hidden border border-white/5">
                  <div className="h-full bg-blue-500 transition-all duration-300" style={{ width: `${Math.max(5, trainingProgress)}%` }} />
                </div>
              </div>
            )}
          </div>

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
                  onChange={(e) => {
                    const val = Math.max(0, parseInt(e.target.value) || 0);
                    setSettings(prev => ({
                      ...prev,
                      inventory_settings: { 
                        ...prev.inventory_settings, 
                        part_specific_quantities: {
                          ...prev.inventory_settings.part_specific_quantities,
                          [currentPartId]: val
                        }
                      }
                    }));
                  }}
                  className="flex-1 bg-transparent px-4 py-3 text-blue-400 font-mono text-xl focus:outline-none"
                />
              </div>
            </div>

            <div className="flex gap-2 mt-2">
              {wizardStep > 0 && (
                <button
                  onClick={() => setWizardStep(prev => prev - 1)}
                  className="px-6 py-4 rounded-2xl bg-slate-800 text-slate-400 hover:text-white border border-white/5 transition-all"
                >
                  Back
                </button>
              )}
              <button
                onClick={() => {
                  if (isLastStep || totalSteps === 0) {
                    // Quantity edits should persist immediately without forcing model retraining.
                    handleSave({ requiresRetraining: false });
                  } else {
                    setWizardStep(prev => prev + 1);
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

          {isExpertMode && (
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
                    {isValidYaml ? 'Config Valid' : 'Confiig Invalid'}
                  </div>
                </div>

                <button
                  onClick={async () => {
                    // Provide a one-click recovery path when manual YAML edits become inconsistent.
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
                  onChange={(e) => handleConfigChange(e.target.value)}
                  spellCheck="false"
                  className="w-full h-64 bg-black/60 border border-white/5 rounded-2xl p-6 text-blue-300 font-mono text-sm focus:outline-none focus:ring-2 focus:ring-blue-500/30 focus:border-blue-500/40 transition-all resize-none shadow-inner"
                />
              </div>
              
              <div className="flex gap-4 mt-6">
                <button
                  // Compliance changes alter model semantics, so expert save path triggers retraining upstream.
                  onClick={() => handleSave({ requiresRetraining: true })}
                  disabled={!isValidYaml || isSaving}
                  className={`flex-1 flex items-center justify-center gap-3 px-6 py-4 rounded-2xl font-black transition-all duration-300 ${!isValidYaml ? 'opacity-50 cursor-not-allowed bg-slate-800' : 'bg-blue-600/20 hover:bg-blue-600 text-blue-400 hover:text-white border border-blue-500/20 active:scale-95'}`}
                >
                  <Save size={18} />
                  <span className="uppercase tracking-widest text-[10px]">Apply Config</span>
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default SettingsView;