import { useEffect, useRef, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import jsyaml from 'js-yaml';

import { API_V1_BASE } from '../lib/apiConfig';
import { fetchSettingsPayload, invalidateSupplyChainCaches } from '../lib/backendApi';

/**
 * Settings editor state and the generate, upload, train and save actions.
 * @returns {{
 *   settings: object | null,
 *   setSettings: import('react').Dispatch<import('react').SetStateAction<object | null>>,
 *   complianceYaml: string,
 *   setComplianceYaml: import('react').Dispatch<import('react').SetStateAction<string>>,
 *   isValidYaml: boolean,
 *   isGenerating: boolean,
 *   isUploading: boolean,
 *   isSaving: boolean,
 *   isTraining: boolean,
 *   trainingProgress: number,
 *   generationProgress: number,
 *   handleGenerateData: () => Promise<void>,
 *   handleFileUpload: (event: Event) => Promise<void>,
 *   handleReset: () => Promise<void>,
 *   handleTrainModel: () => Promise<void>,
 *   handleConfigChange: (newVal: string) => void,
 *   handleSave: (options?: { requiresRetraining?: boolean }) => Promise<void>,
 * }}
 */
export function useSettingsActions() {
  const queryClient = useQueryClient();
  const [settings, setSettings] = useState(null);
  const [complianceYaml, setComplianceYaml] = useState('{}');
  const [isValidYaml, setIsValidYaml] = useState(true);
  const [isGenerating, setIsGenerating] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [isTraining, setIsTraining] = useState(false);
  const [trainingProgress, setTrainingProgress] = useState(0);
  const [generationProgress, setGenerationProgress] = useState(0);
  // Ref mirrors the YAML editor so Save reads the latest text even if React state lags a tick.
  const complianceYamlRef = useRef(complianceYaml);
  const progressPollingRef = useRef({ training: null, generation: null });

  const settingsQuery = useQuery({
    queryKey: ['settings'],
    queryFn: fetchSettingsPayload,
    staleTime: Infinity,
  });

  useEffect(() => {
    const payload = settingsQuery.data;
    if (!payload) return;
    setSettings(payload.data);
    setComplianceYaml(payload.raw);
    complianceYamlRef.current = payload.raw;
    try {
      jsyaml.load(payload.raw);
      setIsValidYaml(true);
    } catch {
      setIsValidYaml(false);
    }
  }, [settingsQuery.data]);

  const stopProgressPolling = (kind) => {
    const timerId = progressPollingRef.current[kind];
    if (timerId) {
      window.clearInterval(timerId);
      progressPollingRef.current[kind] = null;
    }
  };

  const startProgressPolling = (operation, setProgress, kind) => {
    stopProgressPolling(kind);
    const poll = async () => {
      try {
        const res = await fetch(`${API_V1_BASE}/progress/${operation}`);
        if (!res.ok) return;
        const payload = await res.json();
        setProgress(Math.max(0, Math.min(100, Number(payload.progress) || 0)));
      } catch (err) {
        console.error(`Progress polling failed for ${operation}:`, err);
      }
    };

    poll();
    progressPollingRef.current[kind] = window.setInterval(poll, 500);
  };

  const refreshDashboardAfterMutation = async () => {
    await invalidateSupplyChainCaches(queryClient);
  };

  const handleGenerateData = async () => {
    setIsGenerating(true);
    setGenerationProgress(0);
    startProgressPolling('generate_data', setGenerationProgress, 'generation');
    try {
      const res = await fetch(`${API_V1_BASE}/generate_data`, { method: 'POST' });
      const result = await res.json();
      if (result.status === 'success') {
        setGenerationProgress(100);
        await refreshDashboardAfterMutation();
      }
    } catch (err) {
      console.error('DataGen failed:', err);
    } finally {
      stopProgressPolling('generation');
      setIsGenerating(false);
      window.setTimeout(() => setGenerationProgress(0), 400);
    }
  };

  const handleFileUpload = async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    const formData = new FormData();
    formData.append('file', file);
    setIsUploading(true);
    try {
      const res = await fetch(`${API_V1_BASE}/upload_csv`, { method: 'POST', body: formData });
      const result = await res.json();
      if (result.status === 'success') {
        await refreshDashboardAfterMutation();
      }
    } catch (err) {
      console.error('Upload failed:', err);
    } finally {
      setIsUploading(false);
    }
  };

  const handleReset = async () => {
    const res = await fetch(`${API_V1_BASE}/settings/reset`, { method: 'POST' });
    const result = await res.json();
    queryClient.setQueryData(['settings'], { data: result.data, raw: result.raw });
    setSettings(result.data);
    setComplianceYaml(result.raw);
    complianceYamlRef.current = result.raw;
    setIsValidYaml(true);
  };

  const handleTrainModel = async () => {
    setIsTraining(true);
    setTrainingProgress(0);
    startProgressPolling('train', setTrainingProgress, 'training');
    try {
      const res = await fetch(`${API_V1_BASE}/train`, { method: 'POST' });
      const result = await res.json();
      if (result.status === 'success') {
        setTrainingProgress(100);
        alert('Training erfolgreich abgeschlossen: ' + result.message);
        await refreshDashboardAfterMutation();
      }
    } catch (err) {
      console.error('Training failed:', err);
      alert('Fehler beim Training.');
    } finally {
      stopProgressPolling('training');
      setIsTraining(false);
      window.setTimeout(() => setTrainingProgress(0), 400);
    }
  };

  const handleConfigChange = (newVal) => {
    // Keep the ref in sync as a fallback if a save races a late state update.
    complianceYamlRef.current = newVal;
    setComplianceYaml(newVal);
    try {
      jsyaml.load(newVal);
      setIsValidYaml(true);
    } catch {
      setIsValidYaml(false);
    }
  };

  const handleSave = async ({ requiresRetraining = false } = {}) => {
    setIsSaving(true);
    try {
      const rawYaml = complianceYamlRef.current;
      let currentConfig;
      try {
        currentConfig = jsyaml.load(rawYaml);
      } catch (error) {
        throw new Error(`YAML is not valid: ${error.message ?? error}`);
      }
      // Wizard quantities win over values typed only in the YAML editor.
      currentConfig.inventory_settings.part_specific_quantities = settings.inventory_settings.part_specific_quantities;
      const updatedYaml = jsyaml.dump(currentConfig);

      const res = await fetch(`${API_V1_BASE}/settings`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ raw_content: updatedYaml }),
      });

      if (!res.ok) throw new Error(await res.text());

      if (requiresRetraining) {
        await handleTrainModel();
      } else {
        await refreshDashboardAfterMutation();
      }

      await queryClient.invalidateQueries({ queryKey: ['settings'] });
    } catch (err) {
      console.error('Save Error:', err);
      alert('Speichern fehlgeschlagen: ' + err.message);
    } finally {
      setIsSaving(false);
    }
  };

  useEffect(() => {
    return () => {
      stopProgressPolling('training');
      stopProgressPolling('generation');
    };
  }, []);

  return {
    settings,
    setSettings,
    complianceYaml,
    setComplianceYaml,
    isValidYaml,
    isGenerating,
    isUploading,
    isSaving,
    isTraining,
    trainingProgress,
    generationProgress,
    handleGenerateData,
    handleFileUpload,
    handleReset,
    handleTrainModel,
    handleConfigChange,
    handleSave,
  };
}
