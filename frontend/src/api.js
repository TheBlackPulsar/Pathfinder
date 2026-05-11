import { API_V1_BASE } from "./lib/apiConfig.js";

export const fetchProposals = async (partId) => {
  const res = await fetch(`${API_V1_BASE}/proposals/${partId}`);
  if (!res.ok) throw new Error("Fehler beim Laden der Scouts");
  return res.json();
};

export const evaluateChain = async (suppliers) => {
  const res = await fetch(`${API_V1_BASE}/evaluate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(suppliers),
  });
  return res.json();
};