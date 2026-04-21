import React, { useState, useMemo, useEffect, useRef } from 'react';
import { MapContainer, TileLayer, Marker, Popup, useMap, GeoJSON } from 'react-leaflet';
import { Search, MapPin } from 'lucide-react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import 'leaflet-routing-machine';
import * as turf from '@turf/turf';

// --- LEAFLET ICONS ---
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

// --- ROUTING HELPER ---
const RoutingMachine = ({ selectedCoords, onRouteFound, onRouteGeometry }) => {
  const map = useMap();
  const routingControlRef = useRef(null);

  useEffect(() => {
    if (!map || !selectedCoords) return;

    // 1. Instanz erstellen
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
      if (route && routingControlRef.current) { // PRÜFUNG: Ist die Instanz noch da?
        onRouteGeometry(route.coordinates)
        onRouteFound({ 
            totalKm: (route.summary.totalDistance / 1000).toFixed(0), 
            duration: `${Math.floor(route.summary.totalTime / 3600)}h` 
        });
      }
    });

    const container = control.getContainer();
    if (container) container.style.display = 'none';

    // WICHTIG: Cleanup
    return () => {
      if (routingControlRef.current) {
        const control = routingControlRef.current;

        // 1. Erst explizit entfernen lassen, solange das Plugin noch 'lebt'
        try {
          map.removeControl(control);
        } catch (err) {
          console.debug("Manuelle Entfernung fehlgeschlagen, erzwinge Cleanup.");
        }

        // 2. Jetzt erst die Referenzen kappen (Zombie-Modus), 
        // falls noch asynchrone Events in der Warteschlange hängen
        control._map = null;
        if (control._router) control._router = { route: () => {} };
        control._clearLines = () => {};
        
        routingControlRef.current = null;
      }
    };
  }, [map, selectedCoords, onRouteFound]);

  return null;
};

const ChangeView = ({ center }) => {
  const map = useMap();
  useEffect(() => { if (center) map.setView(center, 12); }, [center, map]);
  return null;
};

// --- MAIN VIEW ---
const LocalizationView = ({ companies = [] }) => {
  const [searchTerm, setSearchTerm] = useState("");
  const [mapCenter, setMapCenter] = useState(RPTU_COORDS); 
  const [routeInfo, setRouteInfo] = useState(null);
  const [worldData, setWorldData] = useState(null);
  const [gpiData, setGpiData] = useState({});
  const [activeCountries, setActiveCountries] = useState([]);

  const filteredCompanies = useMemo(() => {
    return companies.filter(c => 
      c.supplier_name.toLowerCase().includes(searchTerm.toLowerCase()) ||
      c.city?.toLowerCase().includes(searchTerm.toLowerCase()) ||
      c.country?.toLowerCase().includes(searchTerm.toLowerCase())
    );
  }, [searchTerm, companies]);

  const getRiskColor = (isoCode) => {
    // Suche das Land im GPI-Datensatz anhand des ISO-Codes
    const countryEntry = Object.values(gpiData).find(entry => entry.iso3c === isoCode);
    
    if (!countryEntry) return "#94a3b8"; // Grau wenn Land nicht gefunden

    const score = countryEntry.score;
    if (score < 1.5) return "#22c55e"; // Grün
    if (score < 2.0) return "#eab308"; // Gelb
    return "#ef4444"; // Rot
  };

  const handleRouteGeometry = (coords, startCoords, endCoords) => {
    if (!worldData) return;

    // 1. Initialisiere mit den Ländern der Marker, damit Start/Ziel IMMER dabei sind
    const initialCountries = new Set();
    
    // Hier prüfen wir, in welchem Land der Start-/Zielmarker liegt
    worldData.features.forEach(feature => {
      const ptStart = turf.point([startCoords[1], startCoords[0]]); // [lng, lat]
      const ptEnd = turf.point([endCoords[1], endCoords[0]]);
      
      if (turf.booleanPointInPolygon(ptStart, feature) || 
          turf.booleanPointInPolygon(ptEnd, feature)) {
        initialCountries.add(feature.properties.ADM0_A3.trim());
      }
    });

    // 2. Bestehende Logik für die Routen-Linie (nur für die Länder dazwischen)
    const allCoords = coords.map(c => [c.lng, c.lat]);
    const step = Math.max(1, Math.floor(allCoords.length / 200));
    const simplifiedCoords = allCoords.filter((_, index) => index % step === 0);
    const routeLine = turf.lineString(simplifiedCoords);
    const bufferedRoute = turf.buffer(routeLine, 5, { units: 'kilometers' });

    worldData.features.forEach(feature => {
      if (turf.booleanIntersects(bufferedRoute, feature)) {
        initialCountries.add(feature.properties.ADM0_A3.trim());
      }
    });

    setActiveCountries(Array.from(initialCountries));
  };

useEffect(() => {
  fetch(`${API_BASE}/gpi_data`) 
    .then(res => res.json())
    .then(data => setGpiData(data))
    .catch(err => console.error("API Fehler:", err));
}, []);

useEffect(() => {
  // Lädt deine von mapshaper konvertierte GeoJSON
  fetch('/ne_50m_admin_0_countries.json')
    .then(res => res.json())
    .then(data => setWorldData(data));
}, []);

const activeSupplier = useMemo(() => {
  return companies.find(c => [c.lat, c.lng].toString() === mapCenter.toString());
}, [companies, mapCenter]);

  return (
    <div className="animate-in fade-in slide-in-from-bottom-8 duration-1000">
      
      {/* 1. HEADER */}
      <div className="sticky top-0 z-40 pb-4 pt-0 -mt-6 bg-slate-950/80 backdrop-blur-md">
        <div className="max-w-6xl mx-auto">
          <div className="flex justify-between items-center bg-slate-900/40 py-3 px-8 rounded-4xl border border-white/10 shadow-2xl ring-1 ring-white/5 min-h-20">
            <h1 className="text-3xl font-black italic tracking-tighter uppercase leading-none text-white flex items-center gap-4">
              <MapPin size={20} className="text-blue-400" />
              Localization
            </h1>
            <div className="relative w-96">
              <Search className="absolute left-4 top-1/2 -translate-y-1/2 text-slate-500" size={18} />
              <input 
                type="text"
                placeholder="Search Supplier, City or Country..."
                className="w-full bg-slate-950/50 border border-white/10 rounded-2xl py-3 pl-12 pr-4 text-white font-mono text-sm focus:outline-none focus:ring-2 focus:ring-blue-500/50 transition-all"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
              />
            </div>
          </div>
        </div>
      </div>

      {/* 2. CONTENT AREA */}
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-8 mt-8">
        
        {/* SIDEBAR */}
        <div className="lg:col-span-1 space-y-6">
          <div className="bg-slate-900/40 border border-white/5 rounded-[2.5rem] p-6 backdrop-blur-xl shadow-2xl">
            
            {routeInfo && (
              <div className="mb-6 p-5 rounded-2xl border border-blue-500/30 bg-blue-500/10 animate-in zoom-in-95">
                <div className="text-[10px] font-black text-blue-400 uppercase tracking-widest mb-1">Est. Logistics</div>
                <div className="text-3xl font-mono font-black text-white">{routeInfo.duration}</div>
                <div className="text-[10px] text-slate-500 font-mono mt-2 uppercase">{routeInfo.totalKm} km total</div>
              </div>
            )}

            <h3 className="text-[10px] font-black text-slate-500 uppercase tracking-[0.3em] mb-6 px-2 text-center">
              Supplier Results
            </h3>

            <div className="space-y-2 max-h-[60vh] overflow-y-auto pr-2 custom-scrollbar">
              <button 
                onClick={() => { setMapCenter(RPTU_COORDS); setRouteInfo(null); setActiveCountries([]); }}
                className="w-full p-4 rounded-xl border border-blue-500/30 bg-blue-600/10 hover:bg-blue-600/20 transition-all text-left mb-4 flex flex-col group"
              >
                <div className="text-[10px] font-black text-blue-400 uppercase tracking-widest">
                    RPTU Kaiserslautern
                </div>
                <div className="text-[9px] font-mono text-white mt-1.5 flex items-center gap-2 opacity-66 group-hover:opacity-100 transition-opacity">
                    <MapPin size={10} className="text-blue-500" />
                    <span>Kaiserslautern, Germany</span>
                </div>
              </button>

              {filteredCompanies.map((c, i) => (
                <button 
                    key={i} 
                    onClick={() => { setMapCenter([c.lat, c.lng]); setRouteInfo(null); setActiveCountries([]); }}
                    className={`w-full p-4 rounded-xl border text-left transition-all group mb-2 flex flex-col
                    ${mapCenter[0] === c.lat ? 'bg-blue-600/20 border-blue-500/50 shadow-inner' : 'bg-slate-950/20 border-white/5 hover:border-white/10'}`}
                >
                    <div className={`text-[10px] font-black uppercase truncate tracking-wider block ${mapCenter[0] === c.lat ? 'text-blue-400' : 'text-white'}`}>
                    {c.supplier_name}
                    </div>

                    {/* Geänderte Anzeige: City, Country statt Koordinaten */}
                    <div className="text-[9px] font-mono text-white mt-1.5 flex items-center gap-2 opacity-66 group-hover:opacity-100 transition-opacity">
                    <MapPin size={10} className={mapCenter[0] === c.lat ? 'text-blue-500' : 'text-white'} /> 
                    <span>{c.city}, {c.country}</span>
                    </div>
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* MAIN MAP AREA */}
        <div className="lg:col-span-3">
          <div className="bg-slate-900/60 border border-white/10 rounded-[3rem] shadow-2xl overflow-hidden relative h-[70vh] min-h-150">
            <MapContainer 
              center={mapCenter} 
              zoom={mapCenter[0] === RPTU_COORDS[0] ? 6 : 13} // Weiter rauszoomen für Risiko-Übersicht
              maxBounds={WORLD_BOUNDS} 
              maxBoundsViscosity={1.0}
              style={{ height: '100%', width: '100%', background: '#0f172a' }}
            >
              <ChangeView center={mapCenter} />
              <TileLayer url="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png" />
              
              {/* CHOROPLETHEN LAYER FÜR COUNTRY RISK */}
              {worldData && (
                <GeoJSON 
                  data={worldData} 
                  style={(feature) => {
                    const isoCode = feature.properties.ADM0_A3;
                    const isRouteActive = activeCountries.length > 0;
                    const isRouteCountry = activeCountries.includes(isoCode);
                    
                    // Farblogik
                    let fillColor;
                    if (isRouteActive) {
                      // Nur Länder auf der Route zeigen Risiko-Farben, Rest wird hellgrau
                      fillColor = isRouteCountry ? getRiskColor(isoCode) : "#e2e8f0";
                    } else {
                      // Standard-Ansicht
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

              {/* ROUTING MACHINE */}
              {mapCenter[0] !== RPTU_COORDS[0] && (
                <RoutingMachine selectedCoords={mapCenter} startCoords={RPTU_COORDS} onRouteFound={setRouteInfo} onRouteGeometry={(coords) => handleRouteGeometry(coords, RPTU_COORDS, mapCenter)} />
              )}

              {/* MARKER */}
              <Marker position={RPTU_COORDS} zIndexOffset={1000} />

              {/* 2. RENDER LOGIK: */}
              {/* A: Wenn Route aktiv: Zeige NUR den aktiven Supplier als Startpunkt */}
              {routeInfo && activeSupplier ? (
                <Marker position={[activeSupplier.lat, activeSupplier.lng]} zIndexOffset={1000}>
                  <Popup>{activeSupplier.supplier_name}</Popup>
                </Marker>
              ) : (
                /* B: Wenn keine Route aktiv: Zeige alle Supplier */
                filteredCompanies.map((c, i) => (
                  <Marker key={`comp-${i}`} position={[c.lat, c.lng]}>
                    <Popup>{c.supplier_name}</Popup>
                  </Marker>
                ))
              )}
            </MapContainer>
          </div>
        </div>

      </div>
    </div>
  );
};

export default LocalizationView;