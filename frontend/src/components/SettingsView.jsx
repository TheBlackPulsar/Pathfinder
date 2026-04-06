import React from 'react';
import { 
  Binary, Activity, Package, RefreshCcw, Loader2, Zap, Save, Check, Cpu, 
  Wrench, Upload
} from 'lucide-react';

const SettingsView = ({ 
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
  handleTrainModel
}) => {
  return (
    /* Äußerer Container ohne pt-10, damit -mt-6 im Header greift */
    <div className="animate-in fade-in zoom-in-95 duration-1000">
      
      {/* HEADER - Identisch mit DecisionLogicView aufgebaut */}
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

      {/* CONTENT GRID - max-w-6xl zentriert den Inhalt unter der Pille */}
      <div className="max-w-6xl mx-auto px-6 mt-8">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6 pb-20">
          
          {/* DATA MANAGEMENT CARD */}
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
          </div>

          {/* CSV UPLOAD CARD */}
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

          {/* KI TRAINING CARD */}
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
          </div>

          {/* ORDER QUANTITY CARD */}
          <div className="bg-slate-900/40 p-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 backdrop-blur-md flex flex-col justify-between">
            <div>
              <div className="flex items-center gap-3 mb-4">
                <div className="p-2 bg-blue-500/10 rounded-lg border border-blue-500/20">
                  <Package size={20} className="text-blue-400" />
                </div>
                <h3 className="text-xl font-bold text-white tracking-tight">Order Quantity</h3>
              </div>
              <p className="text-xs text-slate-500 font-mono uppercase tracking-widest leading-relaxed mb-4">
                Adjusts the globale order quantity.
              </p>
              <div className="relative mb-8">
                <input 
                  type="number"
                  min="0"
                  value={orderQuantity}
                  onChange={(e) => setOrderQuantity(Math.max(0, parseInt(e.target.value) || 0))}
                  className="w-full bg-black/40 border border-white/10 rounded-xl px-4 py-3 text-blue-400 font-mono text-xl focus:outline-none focus:ring-2 focus:ring-blue-500/40 focus:border-blue-500/50 transition-all duration-200"
                />
              </div>
            </div>
            <button
              onClick={handleSaveSettings}
              disabled={isSaving}
              className={`relative flex items-center justify-center gap-3 px-6 py-4 rounded-2xl font-black transition-all duration-300 ${isSaving ? 'bg-slate-800 text-slate-500' : showSuccess ? 'bg-blue-500/20 text-blue-400 border border-blue-500/40' : 'bg-blue-600/10 hover:bg-blue-600 text-blue-400 hover:text-white border border-blue-500/20 active:scale-95 group'}`}
            >
              {isSaving ? <Loader2 className="animate-spin" size={18} /> : showSuccess ? <Check size={18} /> : <Save size={18} />}
              <span className="uppercase tracking-widest text-[10px]">{isSaving ? 'Saving...' : showSuccess ? 'Saved' : 'Save'}</span>
            </button>
          </div>

        </div>
      </div>
    </div>
  );
};

export default SettingsView;