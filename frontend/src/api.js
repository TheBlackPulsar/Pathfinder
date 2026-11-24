import { API_V1_BASE } from "./lib/apiConfig.js";

/**
 * Load the top suppliers of one part.
 * @param {number} partId
 * @returns {Promise<object[]>}
 */
export const fetchProposals = async (partId) => {
  const res = await fetch(`${API_V1_BASE}/proposals/${partId}`);
  if (!res.ok) throw new Error("Fehler beim Laden der Scouts");
  return res.json();
};

/**
 * Score a full chain of selected suppliers.
 * @param {object[]} suppliers
 * @returns {Promise<object>}
 */
export const evaluateChain = async (suppliers) => {
  const res = await fetch(`${API_V1_BASE}/evaluate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(suppliers),
  });
  return res.json();
};
