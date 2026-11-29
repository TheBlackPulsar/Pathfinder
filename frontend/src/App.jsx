import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import {
  Activity, Binary, ChevronDown, ChevronRight, Compass, LayoutDashboard, Lightbulb, Settings,
} from 'lucide-react';

import ChoiceGuideView from './components/ChoiceGuideView';
import SystemGuideView from './components/SystemGuideView';
import SettingsView from './components/SettingsView';

const ModelInsightsView = lazy(() => import('./components/ModelInsightsView'));
const DecisionLogicView = lazy(() => import('./components/DecisionLogicView'));
const LocalizationView = lazy(() => import('./components/LocalizationView'));
import ChainEditorDrawer from './components/ChainEditorDrawer';
import DashboardView from './components/dashboard/DashboardView';
import { useCardCoords } from './hooks/useCardCoords';
import { useDashboardData } from './hooks/useDashboardData';
import { useSettingsActions } from './hooks/useSettingsActions';

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', icon: <LayoutDashboard size={20} />, minLevel: 'user' },
  { id: 'choice', label: 'My Chain', icon: <Lightbulb size={20} />, minLevel: 'user' },
  { id: 'system', label: 'Decision Patterns', icon: <Compass size={20} />, minLevel: 'user' },
  { id: 'analytics', label: 'Model Insights', icon: <Activity size={20} />, minLevel: 'expert' },
  { id: 'logic', label: 'Decision Logic', icon: <Binary size={20} />, minLevel: 'expert' },
  { id: 'settings', label: 'Settings', icon: <Settings size={20} />, minLevel: 'user' },
];

/** Root shell: dashboard, guides, expert views and settings. */
const App = () => {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [isExpertMode, setIsExpertMode] = useState(false);
  const [isSidebarExpanded, setIsSidebarExpanded] = useState(false);
  const [expandedSuppliers, setExpandedSuppliers] = useState([]);
  const [localizationSelection, setLocalizationSelection] = useState(null);
  const [showCardFieldFilters, setShowCardFieldFilters] = useState(false);
  const [chainEditorOpen, setChainEditorOpen] = useState(false);
  const [drawerExpandedSuppliers, setDrawerExpandedSuppliers] = useState([]);
  const [visibleCardFields, setVisibleCardFields] = useState([
    'reliability',
    'lead_time_days',
    'country_risk',
    'co2_per_unit',
    'discount',
    'norm_system',
    'tech_stack',
  ]);
  const userBackendBusyRef = useRef(false);

  const dashboard = useDashboardData(userBackendBusyRef);
  const settings = useSettingsActions();
  const { coords, cardRefs, dashboardPathsRootRef } = useCardCoords({
    isLoading: dashboard.isLoading,
    data: dashboard.data,
    userSelection: dashboard.userSelection,
    expandedSuppliers,
    isSidebarExpanded,
    activeTab,
  });

  userBackendBusyRef.current =
    dashboard.isEvaluating ||
    settings.isGenerating ||
    settings.isUploading ||
    settings.isTraining ||
    settings.isSaving;

  useEffect(() => {
    // Localization is no longer its own tab; clear stale persisted activeTab values.
    if (activeTab === 'localization') setActiveTab('dashboard');
  }, [activeTab]);

  useEffect(() => {
    if (activeTab !== 'choice' && activeTab !== 'logic') {
      setChainEditorOpen(false);
    }
  }, [activeTab]);

  const visibleNavItems = NAV_ITEMS.filter((item) => item.minLevel === 'user' || isExpertMode);

  const selectSupplier = (partId, supplierName) => {
    const next = { ...dashboard.userSelection, [partId]: supplierName };
    dashboard.setUserSelection(next);
    dashboard.runEvaluation(next);
  };

  return (
    <div className="flex bg-slate-950 min-h-screen text-slate-200 font-sans selection:bg-blue-500/30">
      <aside className={`fixed left-0 top-0 h-full bg-slate-900/60 border-r border-white/5 backdrop-blur-2xl z-50 transition-all duration-300 flex flex-col ${isSidebarExpanded ? 'w-64' : 'w-20'}`}>
        <div className="p-6 flex items-center justify-between">
          {isSidebarExpanded && <span className="font-black italic text-xl tracking-tighter text-white">Pathfinder</span>}
          <button onClick={() => setIsSidebarExpanded(!isSidebarExpanded)} className="p-2 hover:bg-white/10 rounded-xl mx-auto transition-all">
            <ChevronDown size={20} className={`transform transition-transform duration-500 ${isSidebarExpanded ? 'rotate-90' : '-rotate-90'}`} />
          </button>
        </div>
        <nav className="grow mt-8 space-y-2 overflow-y-auto px-3">
          {visibleNavItems.map((item) => (
            <div
              key={item.id}
              onClick={() => setActiveTab(item.id)}
              title={item.label}
              className={`flex items-center p-4 rounded-2xl cursor-pointer transition-all group relative ${activeTab === item.id ? 'bg-blue-600/15 text-blue-400 border border-blue-500/20 shadow-lg shadow-blue-900/10' : 'hover:bg-white/5 text-slate-500 hover:text-slate-200'}`}
            >
              <div className="min-w-6 flex justify-center">{item.icon}</div>
              {isSidebarExpanded && <span className="ml-4 font-bold tracking-tight">{item.label}</span>}
            </div>
          ))}
        </nav>
        <div className="p-4 border-t border-white/5 bg-black/20">
          <div className={`flex items-center ${isSidebarExpanded ? 'justify-between px-2' : 'justify-center'}`}>
            {isSidebarExpanded && (
              <div className="flex flex-col">
                <span className="text-[9px] font-black text-blue-500 uppercase tracking-widest">Expert</span>
              </div>
            )}
            <label className="relative inline-flex items-center cursor-pointer">
              <input
                type="checkbox"
                className="sr-only peer"
                checked={isExpertMode}
                onChange={() => {
                  setIsExpertMode((prev) => {
                    const next = !prev;
                    if (!next && (activeTab === 'analytics' || activeTab === 'logic')) {
                      setActiveTab('choice');
                    }
                    return next;
                  });
                }}
              />
              <div className={`
                ${isSidebarExpanded ? 'w-11 h-6' : 'w-8 h-4'}
                bg-slate-800 rounded-full peer
                peer-checked:after:translate-x-full
                after:content-[''] after:absolute after:top-0.5 after:left-0.5
                after:bg-slate-400 after:rounded-full
                ${isSidebarExpanded ? 'after:h-5 after:w-5' : 'after:h-3 after:w-3'}
                after:transition-all peer-checked:bg-blue-600 peer-checked:after:bg-white
              `} />
            </label>
          </div>
        </div>
      </aside>

      <main className={`grow transition-all duration-300 relative ${isSidebarExpanded ? 'ml-64' : 'ml-20'}`}>
        <div className="p-12 max-w-400 mx-auto">
          <Suspense fallback={<div className="p-8 text-sm text-slate-400">Loading view…</div>}>
          {activeTab === 'dashboard' && (
            localizationSelection ? (
              <LocalizationView
                selectedSupplier={localizationSelection}
                onClose={() => setLocalizationSelection(null)}
              />
            ) : (
              <DashboardView
                isExpertMode={isExpertMode}
                evaluation={dashboard.evaluation}
                aiEvaluation={dashboard.aiEvaluation}
                isEvaluating={dashboard.isEvaluating}
                aiChoice={dashboard.aiChoice}
                userSelection={dashboard.userSelection}
                setUserSelection={dashboard.setUserSelection}
                runEvaluation={dashboard.runEvaluation}
                showCardFieldFilters={showCardFieldFilters}
                setShowCardFieldFilters={setShowCardFieldFilters}
                visibleCardFields={visibleCardFields}
                setVisibleCardFields={setVisibleCardFields}
                isLoading={dashboard.isLoading}
                dashboardPathsRootRef={dashboardPathsRootRef}
                coords={coords}
                cardRefs={cardRefs}
                data={dashboard.data}
                expandedSuppliers={expandedSuppliers}
                setExpandedSuppliers={setExpandedSuppliers}
                setLocalizationSelection={setLocalizationSelection}
              />
            )
          )}
          {activeTab === 'choice' && (
            <ChoiceGuideView candidatesByPart={dashboard.data} userSelection={dashboard.userSelection} />
          )}
          {activeTab === 'system' && (
            <SystemGuideView partIds={dashboard.dashboardPartIds} partLabels={dashboard.scoutPartLabelsById} />
          )}
          {activeTab === 'analytics' && (
            <ModelInsightsView availablePartIds={dashboard.dashboardPartIds} scoutPartLabels={dashboard.scoutPartLabelsById} />
          )}
          {activeTab === 'logic' && (
            <DecisionLogicView
              judgeCandidates={dashboard.data}
              userSelection={dashboard.userSelection}
              aiChoice={dashboard.aiChoice}
            />
          )}
          {(activeTab === 'choice' || activeTab === 'logic') && !chainEditorOpen && (
            <button
              type="button"
              onClick={() => setChainEditorOpen(true)}
              className={`fixed top-1/2 z-[80] flex h-16 w-8 -translate-y-1/2 items-center justify-center rounded-r-xl border border-l-0 border-white/10 bg-slate-900/90 text-slate-300 shadow-lg transition-colors hover:text-white ${isSidebarExpanded ? 'left-64' : 'left-20'}`}
              aria-label="Open supplier grid"
            >
              <ChevronRight size={18} aria-hidden />
            </button>
          )}
          {(activeTab === 'choice' || activeTab === 'logic') && (
            <ChainEditorDrawer
              open={chainEditorOpen}
              onClose={() => setChainEditorOpen(false)}
              data={dashboard.data}
              aiChoice={dashboard.aiChoice}
              userSelection={dashboard.userSelection}
              evaluation={dashboard.evaluation}
              aiEvaluation={dashboard.aiEvaluation}
              isEvaluating={dashboard.isEvaluating}
              expandedSuppliers={drawerExpandedSuppliers}
              setExpandedSuppliers={setDrawerExpandedSuppliers}
              visibleCardFields={visibleCardFields}
              onSelectSupplier={selectSupplier}
              onResetToAi={() => {
                dashboard.setUserSelection(dashboard.aiChoice);
                dashboard.runEvaluation(dashboard.aiChoice);
              }}
            />
          )}
          {activeTab === 'settings' && settings.settings && (
            <SettingsView
              data={dashboard.data}
              settings={settings.settings}
              setSettings={settings.setSettings}
              isExpertMode={isExpertMode}
              isTraining={settings.isTraining}
              trainingProgress={settings.trainingProgress}
              handleTrainModel={settings.handleTrainModel}
              isGenerating={settings.isGenerating}
              generationProgress={settings.generationProgress}
              handleGenerateData={settings.handleGenerateData}
              isUploading={settings.isUploading}
              handleFileUpload={settings.handleFileUpload}
              isSaving={settings.isSaving}
              complianceYaml={settings.complianceYaml}
              setComplianceYaml={settings.setComplianceYaml}
              handleConfigChange={settings.handleConfigChange}
              isValidYaml={settings.isValidYaml}
              handleSave={settings.handleSave}
              handleReset={settings.handleReset}
            />
          )}
          </Suspense>
        </div>
      </main>
    </div>
  );
};

export default App;
