import { useEffect, useRef, useState } from 'react';

/**
 * Measure supplier-card centers for the dashboard SVG paths.
 * @param {object} deps
 * @param {boolean} deps.isLoading
 * @param {Record<number, object[]>} deps.data
 * @param {Record<number, string>} deps.userSelection
 * @param {string[]} deps.expandedSuppliers
 * @param {boolean} deps.isSidebarExpanded
 * @param {string} deps.activeTab
 * @returns {{ coords: Record<string, {x: number, y: number}>, cardRefs: import('react').MutableRefObject<Record<string, HTMLElement | null>>, dashboardPathsRootRef: import('react').MutableRefObject<HTMLElement | null> }}
 */
export function useCardCoords({
  isLoading,
  data,
  userSelection,
  expandedSuppliers,
  isSidebarExpanded,
  activeTab,
}) {
  const [coords, setCoords] = useState({});
  const cardRefs = useRef({});
  const dashboardPathsRootRef = useRef(null);

  const updateCoords = () => {
    const root = dashboardPathsRootRef.current;
    if (!root) return;
    const rootRect = root.getBoundingClientRect();
    const newCoords = {};
    Object.keys(cardRefs.current).forEach((key) => {
      const el = cardRefs.current[key];
      if (el) {
        const r = el.getBoundingClientRect();
        // SVG path endpoints are relative to the dashboard container, not the viewport.
        newCoords[key] = {
          x: r.left + r.width / 2 - rootRect.left,
          y: r.top + r.height / 2 - rootRect.top,
        };
      }
    });
    setCoords(newCoords);
  };

  useEffect(() => {
    // Wait for sidebar/card transitions (~450 ms) before measuring card centers.
    const timer = setTimeout(updateCoords, 450);
    window.addEventListener('resize', updateCoords);
    return () => {
      clearTimeout(timer);
      window.removeEventListener('resize', updateCoords);
    };
  }, [isLoading, data, userSelection, expandedSuppliers, isSidebarExpanded, activeTab]);

  return { coords, cardRefs, dashboardPathsRootRef };
}
