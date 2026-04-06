import React, { useState, useMemo, useEffect, useRef } from 'react';
import { MapContainer, TileLayer, Marker, Popup, useMap } from 'react-leaflet';
import { Search, MapPin } from 'lucide-react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import 'leaflet-routing-machine';

// --- LEAFLET ICONS ---
import markerIcon from 'leaflet/dist/images/marker-icon.png';
import markerShadow from 'leaflet/dist/images/marker-shadow.png';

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
const RoutingMachine = ({ selectedCoords, onRouteFound }) => {
  const map = useMap();
  const routingControlRef = useRef(null);

  useEffect(() => {
    if (!map || !selectedCoords) return;
    if (routingControlRef.current) map.removeControl(routingControlRef.current);

    routingControlRef.current = L.Routing.control({
      waypoints: [L.latLng(RPTU_COORDS[0], RPTU_COORDS[1]), L.latLng(selectedCoords[0], selectedCoords[1])],
      lineOptions: { styles: [{ color: '#3b82f6', weight: 4, opacity: 0.8 }] },
      addWaypoints: false,
      draggableWaypoints: false,
      fitSelectedRoutes: true,
      showAlternatives: false,
      createMarker: () => null,
    }).addTo(map);

    routingControlRef.current.on('routesfound', (e) => {
      const route = e.routes[0];
      const distKm = (route.summary.totalDistance / 1000).toFixed(0);
      const hours = route.summary.totalTime / 3600;
      const days = Math.floor(hours / 24);
      const remHours = Math.round(hours % 24);
      onRouteFound({ totalKm: distKm, duration: days > 0 ? `${days}d ${remHours}h` : `${remHours}h` });
    });

    const container = routingControlRef.current.getContainer();
    if (container) container.style.display = 'none';
    return () => { if (routingControlRef.current) map.removeControl(routingControlRef.current); };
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

  const filteredCompanies = useMemo(() => {
    return companies.filter(c => 
      c.supplier_name.toLowerCase().includes(searchTerm.toLowerCase()) ||
      c.city?.toLowerCase().includes(searchTerm.toLowerCase()) ||
      c.country?.toLowerCase().includes(searchTerm.toLowerCase())
    );
  }, [searchTerm, companies]);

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
                onClick={() => { setMapCenter(RPTU_COORDS); setRouteInfo(null); }}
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
                    onClick={() => { setMapCenter([c.lat, c.lng]); setRouteInfo(null); }}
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
              center={mapCenter} zoom={13} maxBounds={WORLD_BOUNDS} maxBoundsViscosity={1.0}
              style={{ height: '100%', width: '100%', background: '#0f172a' }}
            >
              <ChangeView center={mapCenter} />
              <TileLayer url="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png" />
              {mapCenter[0] !== RPTU_COORDS[0] && <RoutingMachine selectedCoords={mapCenter} onRouteFound={setRouteInfo} />}
              <Marker position={RPTU_COORDS}><Popup><strong>RPTU</strong><br/>Kaiserslautern, Germany</Popup></Marker>
              {filteredCompanies.map((c, i) => (
                <Marker key={`comp-${i}`} position={[c.lat, c.lng]}>
                  <Popup>
                    <div className="font-sans">
                      <strong className="text-blue-600">{c.supplier_name}</strong><br/>
                      <span className="text-slate-600 text-xs">{c.city}, {c.country}</span>
                    </div>
                  </Popup>
                </Marker>
              ))}
            </MapContainer>
          </div>
        </div>

      </div>
    </div>
  );
};

export default LocalizationView;