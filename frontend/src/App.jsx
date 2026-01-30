import React, { useState, useEffect, useRef } from 'react';
import { RefreshCcw, ShieldCheck, Zap, Info } from 'lucide-react';

// Beispiel-Daten (später über API vom Backend)
const DATA = {
  "Part 1": [
    { id: "s1", name: "Alpha Corp", price: 450, risk: 10 },
    { id: "s2", name: "Beta Logics", price: 380, risk: 35 }
  ],
  "Part 2": [
    { id: "s3", name: "Global Tech", price: 120, risk: 5 },
    { id: "s4", name: "FastParts", price: 95, risk: 40 },
    { id: "s5", name: "Slow & Steady", price: 110, risk: 15 }
  ],
  "Part 3": [
    { id: "s6", name: "Zenith Ltd", price: 800, risk: 20 },
    { id: "s7", name: "Apex Supply", price: 720, risk: 30 }
  ]
};

const AI_CHOICE = { "Part 1": "s1", "Part 2": "s3", "Part 3": "s6" };

const App = () => {
  const [userSelection, setUserSelection] = useState(AI_CHOICE);
  const [hoverSelection, setHoverSelection] = useState(null);
  const [coords, setCoords] = useState({});
  const cardRefs = useRef({});

  // Berechnet die Positionen der Karten für die SVG-Linien
  const updateCoords = () => {
    const newCoords = {};
    Object.keys(cardRefs.current).forEach(id => {
      const el = cardRefs.current[id];
      if (el) {
        newCoords[id] = {
          x: el.offsetLeft + el.offsetWidth / 2,
          y: el.offsetTop + el.offsetHeight / 2
        };
      }
    });
    setCoords(newCoords);
  };

  useEffect(() => {
    updateCoords();
    window.addEventListener('resize', updateCoords);
    return () => window.removeEventListener('resize', updateCoords);
  }, []);

  const renderPath = (selection, color, isDashed = false) => {
    const parts = Object.keys(DATA);
    let pathD = "";
    
    for (let i = 0; i < parts.length - 1; i++) {
      const startId = selection[parts[i]];
      const endId = selection[parts[i+1]];
      const start = coords[startId];
      const end = coords[endId];
      
      if (start && end) {
        pathD += ` M ${start.x} ${start.y} L ${end.x} ${end.y}`;
      }
    }
    return (
      <path 
        d={pathD} 
        stroke={color} 
        strokeWidth="3" 
        fill="none" 
        strokeDasharray={isDashed ? "8,8" : "0"} 
        className="transition-all duration-300 ease-in-out"
      />
    );
  };

  return (
    <div className="p-8 max-w-7xl mx-auto">
      {/* Header mit Score & Reset */}
      <header className="flex justify-between items-end mb-12">
        <div>
          <h1 className="text-4xl font-black tracking-tighter italic">PATHLIGHT</h1>
          <p className="text-slate-400">Interactive Supply Chain Sandbox</p>
        </div>
        
        <div className="flex gap-6 items-center">
          <div className="text-right">
            <span className="text-xs font-bold text-slate-500 uppercase block">AI Optimal</span>
            <span className="text-2xl font-mono text-blue-400">94.2%</span>
          </div>
          <div className="text-right border-l border-slate-800 pl-6">
            <span className="text-xs font-bold text-slate-500 uppercase block">Your Config</span>
            <span className={`text-2xl font-mono ${userSelection === AI_CHOICE ? 'text-slate-400' : 'text-amber-400'}`}>
              89.7%
            </span>
          </div>
          <button 
            onClick={() => setUserSelection(AI_CHOICE)}
            className="p-3 bg-slate-800 hover:bg-slate-700 rounded-full transition-colors"
          >
            <RefreshCcw size={20} />
          </button>
        </div>
      </header>

      {/* Main Graph Area */}
      <div className="relative min-h-[500px]">
        {/* SVG Overlay */}
        <svg className="absolute inset-0 w-full h-full z-0 opacity-60">
          {renderPath(AI_CHOICE, "#1e40af")} {/* Dunkelblau für AI */}
          {renderPath(userSelection, "#fbbf24")} {/* Gold für User */}
          {hoverSelection && renderPath(
            {...userSelection, [hoverSelection.part]: hoverSelection.id}, 
            "#fbbf24", 
            true
          )}
        </svg>

        {/* Columns */}
        <div className="relative z-10 flex justify-between">
          {Object.entries(DATA).map(([partName, suppliers]) => (
            <div key={partName} className="flex flex-col gap-6 w-56">
              <h2 className="text-center text-sm font-bold text-slate-500 uppercase tracking-widest">{partName}</h2>
              {suppliers.map(s => {
                const isAI = AI_CHOICE[partName] === s.id;
                const isUser = userSelection[partName] === s.id;
                
                return (
                  <div
                    key={s.id}
                    ref={el => cardRefs.current[s.id] = el}
                    onMouseEnter={() => setHoverSelection({ part: partName, id: s.id })}
                    onMouseLeave={() => setHoverSelection(null)}
                    onClick={() => setUserSelection(prev => ({...prev, [partName]: s.id}))}
                    className={`
                      relative p-4 rounded-2xl border-2 cursor-pointer transition-all duration-300
                      ${isUser ? 'border-amber-400 bg-amber-400/10 shadow-[0_0_20px_rgba(251,191,36,0.1)]' : 'border-slate-800 bg-slate-900/50'}
                      ${isAI ? 'ring-2 ring-blue-500 ring-offset-4 ring-offset-slate-950' : ''}
                      hover:border-slate-600
                    `}
                  >
                    {isAI && <ShieldCheck className="absolute -top-3 -right-3 text-blue-500 bg-slate-950 rounded-full" size={20} />}
                    <h4 className="font-bold text-slate-100">{s.name}</h4>
                    <div className="flex justify-between mt-2 text-xs font-mono">
                      <span className="text-slate-500">{s.price} €</span>
                      <span className={s.risk > 30 ? 'text-red-400' : 'text-green-400'}>{s.risk}% Risk</span>
                    </div>
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </div>

      {/* Footer Info */}
      <footer className="mt-16 flex gap-4 text-sm text-slate-500 bg-slate-900/30 p-4 rounded-xl border border-slate-800">
        <Info size={18} className="text-blue-400" />
        <p>Blau markierte Karten sind die Empfehlung des **Judge-Modells**. Klicke auf andere Lieferanten, um alternative Pfade zu simulieren (gestrichelte Linie).</p>
      </footer>
    </div>
  );
};

export default App;

