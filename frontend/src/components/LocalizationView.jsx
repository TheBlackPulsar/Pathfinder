import React, { useState, useMemo, useEffect, useRef, useCallback } from 'react';
import { MapContainer, TileLayer, Marker, Popup, useMap, GeoJSON } from 'react-leaflet';
import { MapPin, Clock3, X } from 'lucide-react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import 'leaflet-routing-machine';
import * as turf from '@turf/turf';

import markerIcon from 'leaflet/dist/images/marker-icon.png';
import markerShadow from 'leaflet/dist/images/marker-shadow.png';

const API_BASE = "http://localhost:8000/api/v1";

let DefaultIcon = L.icon({
    iconUrl: markerIcon,
    shadowUrl: markerShadow,
    iconSize: [25, 41],
    iconAnchor: [12, 41]
});
L.Marker.prototype.options.icon = DefaultIcon;

const RPTU_COORDS = [49.424639, 7.753432];
const WORLD_BOUNDS = [[-90, -180], [90, 180]];

const RoutingMachine = ({ selectedCoords, onRouteFound, onRouteGeometry }) => {
  const map = useMap();
  const routingControlRef = useRef(null);
  const onRouteFoundRef = useRef(onRouteFound);
  const onRouteGeometryRef = useRef(onRouteGeometry);

  useEffect(() => {
    onRouteFoundRef.current = onRouteFound;
  }, [onRouteFound]);

  useEffect(() => {
    onRouteGeometryRef.current = onRouteGeometry;
  }, [onRouteGeometry]);

  useEffect(() => {
    if (!map || !selectedCoords) return;

    const control = L.Routing.control({
      waypoints: [L.latLng(RPTU_COORDS[0], RPTU_COORDS[1]), L.latLng(selectedCoords[0], selectedCoords[1])],
      lineOptions: { styles: [{ color: '#3b82f6', weight: 4, opacity: 0.8 }] },
      addWaypoints: false,
      draggableWaypoints: false,
      fitSelectedRoutes: true,
      showAlternatives: false,
      createMarker: () => null,
    }).addTo(map);

    routingControlRef.current = control;

    control.on('routesfound', (e) => {
      const route = e.routes[0];
      if (route && routingControlRef.current) {
        onRouteGeometryRef.current?.(route.coordinates);
        onRouteFoundRef.current?.({
            totalKm: (route.summary.totalDistance / 1000).toFixed(0), 
            duration: `${Math.floor(route.summary.totalTime / 3600)}h` 
        });
      }
    });
    control.on('routingerror', (e) => {
      console.error("Routing error:", e?.error || e);
    });

    const container = control.getContainer();
    if (container) container.style.display = 'none';

    return () => {
      if (routingControlRef.current) {
        const activeControl = routingControlRef.current;

        try {
          if (activeControl._router && typeof activeControl._router.abort === "function") {
            activeControl._router.abort();
          }
          activeControl.off();
          if (activeControl._map) {
            map.removeControl(activeControl);
          }
        } catch (err) {
          console.debug("Routing control cleanup fallback:", err);
        }
        routingControlRef.current = null;
      }
    };
  }, [map, selectedCoords]);

  return null;
};

const ChangeView = ({ center }) => {
  const map = useMap();
  useEffect(() => { if (center) map.setView(center, 12); }, [center, map]);
  return null;
};

const LocalizationView = ({ selectedSupplier, onClose }) => {
  const [mapCenter, setMapCenter] = useState(RPTU_COORDS);
  const [routeInfo, setRouteInfo] = useState(null);
  const [worldData, setWorldData] = useState(null);
  const [gpiData, setGpiData] = useState({});
  const [activeCountries, setActiveCountries] = useState([]);

  const supplierCoords = useMemo(() => {
    if (!selectedSupplier || selectedSupplier.lat == null || selectedSupplier.lng == null) {
      return null;
    }
    return [selectedSupplier.lat, selectedSupplier.lng];
  }, [selectedSupplier]);

  const getRiskColor = (isoCode) => {
    const countryEntry = Object.values(gpiData).find(entry => entry.iso3c === isoCode);
    
    if (!countryEntry) return "#94a3b8";

    const score = countryEntry.score;
    if (score < 1.5) return "#22c55e";
    if (score < 2.0) return "#eab308";
    return "#ef4444";
  };

  const updateActiveRouteCountries = useCallback((coords, startCoords, endCoords) => {
    if (!worldData) return;

    // Always include origin/destination countries so endpoints stay highlighted even when routing geometry is coarse.
    const initialCountries = new Set();
    
    worldData.features.forEach(feature => {
      const ptStart = turf.point([startCoords[1], startCoords[0]]);
      const ptEnd = turf.point([endCoords[1], endCoords[0]]);
      
      if (turf.booleanPointInPolygon(ptStart, feature) || 
          turf.booleanPointInPolygon(ptEnd, feature)) {
        initialCountries.add(feature.properties.ADM0_A3.trim());
      }
    });

    const allCoords = coords.map(c => [c.lng, c.lat]);
    // Downsampling keeps turf operations responsive on long routes without changing map-level interpretation.
    const step = Math.max(1, Math.floor(allCoords.length / 200));
    const simplifiedCoords = allCoords.filter((_, index) => index % step === 0);
    // Small buffer trades geometric precision for stable country-crossing detection near borders/coastlines.
    const routeLine = turf.lineString(simplifiedCoords);
    const bufferedRoute = turf.buffer(routeLine, 5, { units: 'kilometers' });

    worldData.features.forEach(feature => {
      if (turf.booleanIntersects(bufferedRoute, feature)) {
        initialCountries.add(feature.properties.ADM0_A3.trim());
      }
    });

    setActiveCountries(Array.from(initialCountries));
  }, [worldData]);

useEffect(() => {
  fetch(`${API_BASE}/gpi_data`) 
    .then(res => res.json())
    .then(data => setGpiData(data))
    .catch(err => console.error("API Fehler:", err));
}, []);

useEffect(() => {
  fetch('/ne_50m_admin_0_countries.json')
    .then(res => res.json())
    .then(data => setWorldData(data));
}, []);

useEffect(() => {
  if (!supplierCoords) return;
  setMapCenter(supplierCoords);
  setRouteInfo(null);
  setActiveCountries([]);
}, [supplierCoords]);

  const handleRouteGeometry = useCallback((coords) => {
    if (!supplierCoords) return;
    updateActiveRouteCountries(coords, RPTU_COORDS, supplierCoords);
  }, [supplierCoords, updateActiveRouteCountries]);

  return (
    <div className="animate-in fade-in slide-in-from-bottom-8 duration-1000">
      
      <div className="sticky top-0 z-40 pb-4 pt-0 -mt-6 bg-slate-950/80 backdrop-blur-md">
        <div className="max-w-6xl mx-auto">
          <div className="flex justify-between items-center bg-slate-900/40 py-3 px-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 min-h-20 gap-6">
            <div className="flex flex-col">
              <h1 className="text-xl font-black tracking-tight uppercase text-white flex items-center gap-3">
                <MapPin size={18} className="text-blue-400" />
                Route Overview
              </h1>
              <div className="text-[11px] font-mono text-slate-300 mt-1">
                {selectedSupplier?.supplier_name || "Unknown Supplier"} {'->'} RPTU Kaiserslautern
              </div>
            </div>
            <div className="flex items-center gap-5">
              <div className="text-right">
                <div className="text-[9px] uppercase tracking-widest text-slate-500 font-bold">Estimated Time</div>
                <div className="text-lg font-mono font-black text-white flex items-center gap-2 justify-end">
                  <Clock3 size={14} className="text-blue-400" />
                  {routeInfo?.duration || "--"}
                </div>
              </div>
              <button
                onClick={onClose}
                className="p-2 rounded-full border border-white/15 hover:border-white/40 hover:bg-white/10 text-slate-300 hover:text-white transition-all"
                aria-label="Close localization view"
              >
                <X size={18} />
              </button>
            </div>
          </div>
        </div>
      </div>

      <div className="mt-8">
        <div className="bg-slate-900/60 border border-white/10 rounded-[3rem] shadow-2xl overflow-hidden relative h-[72vh] min-h-[640px]">
            <MapContainer 
              center={mapCenter} 
              zoom={mapCenter[0] === RPTU_COORDS[0] ? 6 : 13}
              maxBounds={WORLD_BOUNDS} 
              maxBoundsViscosity={1.0}
              style={{ height: '100%', width: '100%', background: '#0f172a' }}
            >
              <ChangeView center={mapCenter} />
              <TileLayer url="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png" />
              
              {worldData && (
                <GeoJSON 
                  data={worldData} 
                  style={(feature) => {
                    const isoCode = feature.properties.ADM0_A3;
                    const isRouteActive = activeCountries.length > 0;
                    const isRouteCountry = activeCountries.includes(isoCode);
                    
                    let fillColor;
                    if (isRouteActive) {
                      fillColor = isRouteCountry ? getRiskColor(isoCode) : "#e2e8f0";
                    } else {
                      fillColor = getRiskColor(isoCode);
                    }

                    return {
                      fillColor: fillColor,
                      weight: 1,
                      color: 'white',
                      fillOpacity: isRouteActive && !isRouteCountry ? 0.3 : 0.7
                    };
                  }}
                />
              )}

              {supplierCoords && (
                <RoutingMachine
                  selectedCoords={supplierCoords}
                  onRouteFound={setRouteInfo}
                  onRouteGeometry={handleRouteGeometry}
                />
              )}

              <Marker position={RPTU_COORDS} zIndexOffset={1000} />
              {selectedSupplier?.lat != null && selectedSupplier?.lng != null && (
                <Marker position={[selectedSupplier.lat, selectedSupplier.lng]} zIndexOffset={1000}>
                  <Popup>{selectedSupplier.supplier_name}</Popup>
                </Marker>
              )}
            </MapContainer>
        </div>
      </div>
    </div>
  );
};

export default LocalizationView;