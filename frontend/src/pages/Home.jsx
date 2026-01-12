/* eslint-disable no-unused-vars */
import { useState, useEffect } from "react"; 

export default function Home() {
  // HCI-KONFORMES FARBSCHEMA
  const colorPrimaryDark = "#0B132B";    
  const colorPrimaryLight = "#00A8E8";   
  const colorBackground = "#F4F4F4";     
  // Original Akzente:
  const colorAccentTurquoise = "#3EDBF0"; 
  const colorAccentViolet = "#8E2DE2";   
  const colorWhite = "#FFFFFF";          
  
  // BARRIEREFREIE AKZENTE
  const colorAccessibleHighlight = "#FFD700"; 
  const colorAccessibleError = "#FF4500";     
  const colorAccessibleButton = "#32CD32";    

  // Zustände
  const [currentMode, setCurrentMode] = useState('light'); 
  const [isDropdownOpen, setIsDropdownOpen] = useState(false);
  const [files, setFiles] = useState([]);
  const [error, setError] = useState("");

  // Modus-Logik: Laden/Speichern aus localStorage
  useEffect(() => {
    const storedMode = localStorage.getItem('pathlight_mode');
    if (storedMode) {
      setCurrentMode(storedMode);
    }
  }, []);

  useEffect(() => {
    localStorage.setItem('pathlight_mode', currentMode);
  }, [currentMode]);

  // Funktion zum Umschalten des Modus und Schließen des Dropdowns
  const setMode = (mode) => {
    setCurrentMode(mode);
    setIsDropdownOpen(false);
  };

  // KONDITIONALE FARBDEFINITIONEN
  const isColorblind = currentMode === 'colorblind';
  const isDarkMode = currentMode === 'dark' || isColorblind;

  // Hintergrund & Vordergrund
  const currentBackground = isDarkMode ? colorPrimaryDark : colorBackground;
  const currentForeground = isDarkMode ? colorWhite : colorPrimaryDark;
  const currentCardBackground = isDarkMode ? "#1B2A41" : colorWhite; 

  // Akzente (dynamisch)
  let currentAccent, currentButtonActiveBg, currentButtonActiveColor, currentErrorColor;

  if (isColorblind) {
      currentAccent = colorAccessibleHighlight;
      currentButtonActiveBg = colorAccessibleButton;
      currentButtonActiveColor = colorPrimaryDark; 
      currentErrorColor = colorAccessibleError;
  } else if (isDarkMode) {
      currentAccent = colorAccentTurquoise;
      currentButtonActiveBg = colorPrimaryLight;
      currentButtonActiveColor = colorWhite;
      currentErrorColor = colorAccentViolet;
  } else {
      currentAccent = colorPrimaryLight;
      currentButtonActiveBg = colorAccentTurquoise;
      currentButtonActiveColor = colorPrimaryDark;
      currentErrorColor = colorAccentViolet;
  }
  
  // Handlers bleiben unverändert...
  const handleFiles = (event) => {
    const selectedFiles = Array.from(event.target.files);
    const csvFiles = selectedFiles.filter(f => f.name.endsWith(".csv"));
    const pklFiles = selectedFiles.filter(f => f.name.endsWith(".pkl"));
    const invalidFiles = selectedFiles.filter(f => !f.name.endsWith(".csv") && !f.name.endsWith(".pkl"));

    if (invalidFiles.length > 0) {
      setError("❌ Nur .csv und .pkl Dateien sind erlaubt.");
      setFiles([]);
      return;
    }

    if (!((csvFiles.length === 2 && pklFiles.length === 0) || (csvFiles.length === 1 && pklFiles.length === 1))) {
      setError("❌ Bitte lade entweder 2 CSV-Dateien oder 1 CSV-Datei und 1 PKL-Datei hoch.");
      setFiles([]);
      return;
    }

    setError("");
    setFiles(selectedFiles);
  };

  const handleUpload = () => {
    if (files.length === 0) return;
    alert(`Dateien ausgewählt: ${files.map(f => f.name).join(", ")}`);
  };

  // Styles (Dynamisch angepasst)
  const mainContainerStyle = {
    backgroundColor: currentCardBackground, 
    padding: "3rem",
    borderRadius: "16px",
    boxShadow: isDarkMode 
      ? `0 0 30px ${currentAccent}80`
      : `
        -10px -10px 20px ${colorWhite},
        10px 10px 20px rgba(11, 19, 43, 0.15) 
      `,
    width: "100%",
    maxWidth: "500px",
    display: "flex",
    flexDirection: "column",
    alignItems: "stretch",
    transition: 'all 0.5s ease-in-out',
    border: isDarkMode ? `1px solid ${currentAccent}40` : `1px solid ${colorPrimaryLight}30`,
  };

  const headerStyle = {
    position: 'relative', 
    backgroundColor: colorPrimaryDark,
    color: colorWhite,
    padding: "1rem 2rem",
    borderRadius: "12px",
    width: "100%",
    maxWidth: "500px", 
    textAlign: "center",
    marginBottom: "3rem",
    boxShadow: `
      inset 0 0 10px ${currentAccent}40, 
      0 0 20px ${currentAccent}40, 
      0 6px 15px rgba(0,0,0,0.4) 
    `,
    border: isDarkMode ? `1px solid ${currentAccent}` : `1px solid ${colorPrimaryLight}30`,
    transition: 'all 0.5s ease-in-out',
  };
  
  // 1. Dropdown Toggle Button Style (Fixed Position)
  const modeToggleButton = {
    position: 'fixed', 
    top: '1.5rem',
    right: '1.5rem',
    backgroundColor: colorPrimaryLight + '20',
    color: currentAccent,
    border: `1px solid ${currentAccent}`,
    borderRadius: '8px',
    padding: '0.4rem 0.8rem',
    cursor: 'pointer',
    fontSize: '0.9rem',
    fontWeight: 'bold',
    transition: 'all 0.2s',
    zIndex: 1000,
  };
  
  // 2. Dropdown Menü Style (Fixed Position)
  const dropdownMenu = {
    position: 'fixed', 
    top: '4.5rem', 
    right: '1.5rem', 
    backgroundColor: currentCardBackground,
    border: `1px solid ${currentAccent}`,
    borderRadius: '8px',
    boxShadow: '0 4px 12px rgba(0,0,0,0.2)',
    width: '200px',
    zIndex: 1000,
    overflow: 'hidden',
  };
  
  // Dropdown Item Style
  const dropdownItem = (mode) => ({
    padding: '0.75rem 1rem',
    cursor: 'pointer',
    color: currentMode === mode ? currentAccent : currentForeground,
    backgroundColor: currentMode === mode ? currentAccent + '20' : 'transparent',
    fontWeight: currentMode === mode ? 'bold' : 'normal',
    transition: 'all 0.2s',
    borderBottom: `1px solid ${currentAccent}10`,
  });

  // Mode Map für die Anzeige (KORRIGIERT: Nur der Text im Label)
  const modeMap = {
      'light': { label: 'Hell', icon: '☀️' }, 
      'dark': { label: 'Dunkel', icon: '🌙' },
      'colorblind': { label: 'Barrierefrei', icon: '👓' }
  };
  
  return (
    <div style={{
      height: "100vh",
      width: "100vw",
      margin: 0,
      backgroundColor: currentBackground,
      backgroundImage: `radial-gradient(${currentAccent}09 1px, transparent 1px), radial-gradient(${currentAccent}09 1px, ${currentBackground} 1px)`,
      backgroundSize: '20px 20px',
      backgroundPosition: '0 0, 10px 10px',
      
      display: "flex",
      flexDirection: "column",
      alignItems: "center",
      justifyContent: "center",
      padding: "2rem 0",
      fontFamily: "'Segoe UI', Roboto, sans-serif",
      overflow: 'hidden',
      boxSizing: 'border-box',
    }}>
      
      {/* MODE TOGGLE BUTTON MIT DROPDOWN (Fixed Position Viewport Right Top) */}
      <div style={{ position: 'relative' }}>
          <button
            onClick={() => setIsDropdownOpen(prev => !prev)}
            style={{
                ...modeToggleButton,
                boxShadow: isDropdownOpen ? `0 0 10px ${currentAccent}` : 'none',
            }}
            onMouseEnter={e => { e.currentTarget.style.backgroundColor = currentAccent + '40'; }}
            onMouseLeave={e => { e.currentTarget.style.backgroundColor = isDropdownOpen ? currentAccent + '40' : colorPrimaryLight + '20'; }}
          >
            Modus: {modeMap[currentMode].icon} {modeMap[currentMode].label} ▾ {/* ANZEIGE DES AKTUELLEN STATUS MIT ICON */}
          </button>

          {isDropdownOpen && (
            <div style={dropdownMenu}>
              {Object.keys(modeMap).map(mode => (
                <div
                  key={mode}
                  style={dropdownItem(mode)}
                  onClick={() => setMode(mode)}
                  onMouseEnter={e => e.currentTarget.style.backgroundColor = currentAccent + '40'}
                  onMouseLeave={e => e.currentTarget.style.backgroundColor = currentMode === mode ? currentAccent + '20' : 'transparent'}
                >
                  {/* KORRIGIERT: Icon und Label werden separat hinzugefügt */}
                  {modeMap[mode].icon} {modeMap[mode].label} 
                </div>
              ))}
            </div>
          )}
      </div>

      {/* Header (Pathlight Box) */}
      <header style={headerStyle}>
        <h1 style={{ 
          color: currentAccent, 
          margin: 0, 
          letterSpacing: "2px",
          fontSize: "1.8rem"
        }}>
          Pathlight
        </h1>
      </header>
      
      {/* Upload Container bleibt unverändert... */}
      <main style={mainContainerStyle}>
        
        {/* Label */}
        <label htmlFor="file-upload" style={{
          fontWeight: "600",
          color: currentForeground,
          marginBottom: "1.5rem",
          fontSize: "1.1rem",
          textAlign: "center",
          transition: 'color 0.3s'
        }}>
          Dateien auswählen (.csv / .pkl)
        </label>

        {/* File Input */}
        <input
          id="file-upload"
          type="file"
          multiple
          onChange={handleFiles}
          style={{
            marginBottom: "1.5rem",
            padding: "0.75rem",
            border: `1px solid ${currentAccent}50`,
            borderRadius: "6px",
            backgroundColor: isDarkMode ? colorPrimaryDark : colorBackground,
            color: currentForeground,
            boxShadow: isDarkMode 
              ? `inset 0 0 8px rgba(0,0,0,0.5)` 
              : `inset 2px 2px 5px rgba(0,0,0,0.1), inset -2px -2px 5px ${colorWhite}`,
            transition: 'all 0.3s'
          }}
        />

        {/* Upload Button */}
        <button
          onClick={handleUpload}
          disabled={files.length === 0}
          style={{
            backgroundColor: files.length > 0 ? currentButtonActiveBg : currentBackground, 
            color: files.length > 0 ? currentButtonActiveColor : currentForeground + 'B3',
            border: "none",
            borderRadius: "8px",
            padding: "1rem 1.5rem",
            fontWeight: "bold",
            cursor: files.length > 0 ? "pointer" : "not-allowed",
            marginBottom: "1rem",
            fontSize: "1.1rem",
            boxShadow: files.length > 0 ? `0 4px 10px ${currentButtonActiveBg}80` : 'none',
            transition: "all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1)",
          }}
          onMouseEnter={e => { 
            if (files.length > 0) { 
              e.currentTarget.style.backgroundColor = currentAccent; 
              e.currentTarget.style.color = currentButtonActiveColor; 
              e.currentTarget.style.boxShadow = `0 0 15px ${currentAccent}`;
              e.currentTarget.style.transform = 'translateY(-1px)';
            } 
          }}
          onMouseLeave={e => { 
            if (files.length > 0) { 
              e.currentTarget.style.backgroundColor = currentButtonActiveBg; 
              e.currentTarget.style.color = currentButtonActiveColor;
              e.currentTarget.style.boxShadow = `0 4px 10px ${currentButtonActiveBg}80`;
              e.currentTarget.style.transform = 'translateY(0)';
            }
          }}
        >
          Upload starten
        </button>

        {/* Error Message */}
        {error && (
          <div style={{
            color: currentErrorColor,
            fontWeight: "bold",
            marginTop: "1.5rem",
            textAlign: "center",
            padding: "0.75rem",
            backgroundColor: `${currentErrorColor}10`,
            border: `1px solid ${currentErrorColor}`,
            borderRadius: "8px",
          }}>
            {error}
          </div>
        )}

        {/* Selected Files */}
        {files.length > 0 && !error && (
          <div style={{
            marginTop: "1.5rem",
            color: currentForeground,
            width: "100%",
            borderTop: `1px solid ${currentAccent}50`,
            paddingTop: "1rem"
          }}>
            <strong>✅ Ausgewählte Dateien:</strong>
            <ul style={{ paddingLeft: "1.2rem", listStyleType: "none" }}>
              {files.map(f => (
                <li key={f.name} style={{ margin: "0.3rem 0", position: 'relative', paddingLeft: '1.2rem' }}>
                  <span style={{ 
                      position: 'absolute', 
                      left: 0, 
                      top: '50%', 
                      transform: 'translateY(-50%)',
                      color: currentAccent, 
                      fontSize: '1.2em' 
                  }}>•</span> 
                  {f.name}
                </li>
              ))}
            </ul>
          </div>
        )}
      </main>
    </div>
  );
}