import { useEffect, useRef, useState } from 'react';

function sameCoords(previous, next) {
  const previousKeys = Object.keys(previous);
  const nextKeys = Object.keys(next);
  if (previousKeys.length !== nextKeys.length) return false;
  return nextKeys.every((key) => {
    const before = previous[key];
    const after = next[key];
    return before && after && before.x === after.x && before.y === after.y;
  });
}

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

  useEffect(() => {
    let frame = 0;
    const measure = () => {
      if (activeTab !== 'dashboard') return;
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
      setCoords((prev) => (sameCoords(prev, newCoords) ? prev : newCoords));
    };

    // Wait for sidebar/card transitions (~450 ms) before measuring card centers.
    const timer = setTimeout(measure, 450);
    const onResize = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(measure);
    };
    window.addEventListener('resize', onResize);
    return () => {
      clearTimeout(timer);
      cancelAnimationFrame(frame);
      window.removeEventListener('resize', onResize);
    };
  }, [isLoading, data, userSelection, expandedSuppliers, isSidebarExpanded, activeTab]);

  return { coords, cardRefs, dashboardPathsRootRef };
}
