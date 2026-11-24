import * as turf from '@turf/turf';

/**
 * ISO3 codes of countries the route touches, including start and end.
 * @param {object | null} worldData
 * @param {{lat: number, lng: number}[]} coords
 * @param {number[]} startCoords
 * @param {number[]} endCoords
 * @returns {string[]}
 */
export function countriesAlongRoute(worldData, coords, startCoords, endCoords) {
  if (!worldData) return [];

  const countries = new Set();

  // Always keep start and end countries even if the corridor sampling misses them.
  worldData.features.forEach((feature) => {
    const startPoint = turf.point([startCoords[1], startCoords[0]]);
    const endPoint = turf.point([endCoords[1], endCoords[0]]);
    if (turf.booleanPointInPolygon(startPoint, feature) || turf.booleanPointInPolygon(endPoint, feature)) {
      countries.add(feature.properties.ADM0_A3.trim());
    }
  });

  const allCoords = coords.map((point) => [point.lng, point.lat]);
  // Sample every nth point so turf stays fast on long OSRM polylines.
  const step = Math.max(1, Math.floor(allCoords.length / 200));
  const simplifiedCoords = allCoords.filter((_, index) => index % step === 0);
  const routeLine = turf.lineString(simplifiedCoords);
  // 5 km buffer catches border crossings near the drawn road.
  const bufferedRoute = turf.buffer(routeLine, 5, { units: 'kilometers' });

  worldData.features.forEach((feature) => {
    if (turf.booleanIntersects(bufferedRoute, feature)) {
      countries.add(feature.properties.ADM0_A3.trim());
    }
  });

  return Array.from(countries);
}
