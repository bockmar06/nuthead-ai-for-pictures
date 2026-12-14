// Photo processing 4-step wizard: input, filters & culling, RAW check & local processing mode, output/naming & start.
(() => {
  const PREFS_KEY = "nuthead_photo_prefs_v1";

  const de = {
    photoTitle: "Bildbearbeitung",
    photoDescription: "Sortiert unscharfe & geschlossene Bilder aus, bearbeitet Fotos auf Wunsch lokal per KI und benennt sie chronologisch.",
    photoTabInput: "Eingabe",
    photoTabFilter: "Filter & Aussortieren",
    photoTabModel: "RAW & Bearbeitung",
    photoTabNaming: "Benennung & Start",
    photoSourcesTitle: "Eingabeordner & Fotos",
    photoSourcesHelp: "Ziehe RAW- und Bildordner oder einzelne Fotos hierher (CR2, CR3, NEF, ARW, DNG, RAF, RW2, ORF, JPG, TIFF, HEIC…).",
    photoDropEmpty: "Ordner oder Fotos hierher ziehen — oder klicken zum Auswählen",
    photoDropMore: "Weitere Ordner oder Fotos hinzufügen",
    photoPickSourcesBtn: "+ Ordner / Dateien wählen",
    photoRecursiveShort: "Unterordner",
    photoOutputTitle: "Ausgabeordner & Projekt",
    photoOutputLabel: "Ausgabeordner",
    photoOutputPh: "Zielordner für fertige Fotos wählen…",
    photoChooseOutputBtn: "Ordner wählen",
    photoDefaultProjName: "Bildbearbeitung",
    photoOverlapWarn: "Ausgabeordner ist identisch mit einem Eingabeordner — bitte einen eigenen (Unter-)Ordner wählen.",
    photoSourceModeLabel: "RAW / JPEG-Auswahl",
    photoModeRawPrefer: "RAW bevorzugt (JPG als Fallback)",
    photoModeRawOnly: "Nur RAW-Dateien",
    photoModeJpegOnly: "Nur JPEG / Nicht-RAW",
    photoModeAll: "Alle erkannten Bilder (RAW + JPG)",
    photoDetectedCameras: "Erkannte Kameras",
    photoAllCameras: "Alle Kameras",
    photoCullingTitle: "Automatisches Aussortieren (Vorverarbeitung)",
    photoCullingSub: "Entfernt unscharfe Aufnahmen, geschlossene Augen und wählt pro Serienbild-Gruppe das schärfste Foto.",
    photoCullingEnable: "Unscharfe, Blinzler & Serien-Dubletten automatisch aussortieren",
    photoCullSensitivity: "Strenge",
    photoSensSoft: "Sanft (behält mehr)",
    photoSensBalanced: "Ausgewogen",
    photoSensStrict: "Streng (nur Top-Schärfe)",
    photoDropBlurry: "Unscharfe / verwackelte Bilder verwerfen",
    photoDropBlinks: "Bilder mit geschlossenen Augen verwerfen",
    photoGroupBursts: "Serienbilder gruppieren (nur bestes behalten)",
    photoMinFocus: "Mindest-Schärfe",
    photoMinFocusAuto: "Auto",
    photoRawCheckTitle: "RAW-Kompatibilität & Scan",
    photoRawCheckSub: "Prüft alle RAW-Dateien lokal auf deinem Mac. Falls neuere Kameras fehlen, kannst du hier gezielt Updates laden.",
    photoRescanBtn: "RAWs neu prüfen",
    photoOpenRawModalBtn: "RAW-Kompatibilität aktualisieren…",
    photoScanPending: "Füge in Schritt 1 Fotos oder Ordner hinzu.",
    photoScanRunning: (done, total) => `Scanne Fotos & Metadaten… ${done}/${total}`,
    photoScanResultOk: (total, raws) => `${total} Fotos lesbar (${raws} RAWs) — alles bereit.`,
    photoScanResultBad: (total, raws, bad) => `${total} Fotos gescannt (${raws} RAWs), davon ${bad} nicht lesbare RAW(s).`,
    photoModelSectionTitle: "Verarbeitung",
    photoModelSectionSub: "Läuft vollständig lokal auf deinem Mac — es verlassen keine Fotos deinen Rechner.",
    photoEngineFluxTitle: "Aussortieren & KI-Bildbearbeitung",
    photoEngineFluxDesc: "Sortiert unscharfe und geschlossene Aufnahmen aus und bearbeitet die ausgewählten Fotos lokal auf deinem Mac.",
    photoEngineFastTitle: "Nur aussortieren",
    photoEngineFastDesc: "Sortiert nur unscharfe Aufnahmen, Blinzler und Serienbilder aus und kopiert die ausgewählten Originaldateien unverändert.",
    photoCullReadyBadge: "Sofort bereit",
    photoFluxReadyBadge: "KI-Modell bereit",
    photoFluxMissingBadge: "KI-Modell nicht geladen",
    photoFluxUnsupportedBadge: "Nicht kompatibel",
    photoFluxUnsupportedGpu: "Die lokale KI-Bildbearbeitung erfordert einen Mac mit Apple Silicon und wird auf diesem Gerät nicht angeboten. Wähle stattdessen „Nur aussortieren“.",
    photoFluxUnsupportedRam: (ram) => `Die lokale KI-Bildbearbeitung erfordert mindestens 16 GB Arbeitsspeicher (erkannt: ${ram} GB). Wähle stattdessen „Nur aussortieren“.`,
    photoFluxUnsupportedDisk: (gb) => `Für das lokale KI-Bildmodell werden mindestens 6,5 GB freier Speicherplatz benötigt (aktuell verfügbar: ${gb} GB).`,
    photoFluxDownloadBtn: "KI-Modell hierfür nachladen (~5,1 GB)",
    photoFluxCancelDlBtn: "Download abbrechen",
    photoFluxPickDirBtn: "Vorhandenen Ordner wählen…",
    photoFluxOfflineNote: "Offline-Modus aktiv — Download pausiert. Du kannst einen lokal gespeicherten Modell-Ordner wählen oder „Nur aussortieren“ nutzen.",
    photoFluxDlProgress: (idx, total, pct) => `Lade KI-Modell (${idx}/${total} · ${pct} %)…`,
    photoFluxDlDone: "Lokales KI-Modell erfolgreich geladen und einsatzbereit.",
    photoPromptLabel: "Zusätzlicher Stil / Look (optional)",
    photoPromptPh: "z. B. Warm / Film-Look, sanfter Kontrast…",
    photoPromptBaseNote: "Automatisch immer aktiv: natürliche Hauttöne, sinnvolle Belichtung, keine ausgebrannten Lichter und unverändertes Motiv. Zusätzliche Stilwünsche sind optional.",
    photoPresetNatural: "Natürlich / Editorial",
    photoPresetWarm: "Warm / Film-Look",
    photoPresetCrisp: "Klar / Kontrastreich",
    photoStrengthLabel: "Look-Stärke",
    photoAllowCrop: "Smart-Crop / Geraderichten übernehmen",
    photoExportTiff: "Zusätzlich verlustfreies 16-Bit TIFF exportieren",
    photoNamingTitle: "Benennungskonzept",
    photoPrefixLabel: "Namenspräfix",
    photoSepLabel: "Trennzeichen",
    photoSepUnderscore: "Unterstrich (_)",
    photoSepDash: "Bindestrich (-)",
    photoSepSpace: "Leerzeichen ( )",
    photoSepNone: "Keines",
    photoDigitsLabel: "Ziffernanzahl",
    photoDigits3: "3-stellig (001, 002…)",
    photoDigits4: "4-stellig (0001, 0002…)",
    photoStartNumLabel: "Startnummer",
    photoPreviewHeading: "Vorschau",
    photoPreviewEmpty: "Noch keine Fotos gescannt — Beispielvorschau:",
    photoStartBtn: "Bildbearbeitung starten",
    photoQueuedToast: (title, est) => `„${title}“ eingereiht${est ? ` · ${est}` : ""}`,
    photoEstimateLabel: (est, count, raws) => `Geschätzt: ${est} · ${count} Bilder (${raws} RAW)`,
    photoEstimateMeasuring: "Schätze Verarbeitungszeit…",
    photoEstimateNone: "Noch keine passenden Fotos gefunden.",
    photoNeedSources: "Bitte mindestens einen Foto-Ordner oder eine Bilddatei auswählen.",
    photoNeedOutput: "Bitte einen gültigen Ausgabeordner wählen (nicht identisch mit einem Eingabeordner).",
    photoNeedFluxWeights: "Für die KI-Bildbearbeitung ist das lokale KI-Modell noch nicht geladen. Bitte erst nachladen, einen Modell-Ordner wählen oder „Nur aussortieren“ wählen.",
    photoRawModalTitle: "Nicht lesbare RAW-Dateien erkannt",
    photoRawModalSub: "Folgende RAW-Dateien konnten mit den aktuellen Profilen nicht dekodiert werden:",
    photoRawAutoBtn: "Automatisch nach RAW-Updates suchen",
    photoRawOfflineNote: "Offline-Modus ist aktiv — Online-Suche nach RAW-Profilen ist gesperrt. Lade stattdessen eine lokale XML-/JSON-/TOML-Kameradatei oder deaktiviere den Offline-Modus in den Einstellungen.",
    photoRawAllFailed: "Alle Online-Quellen konnten nicht erreicht werden oder lieferten kein passendes Update. Bitte lade eine eigene Kamera-Definition (.xml, .json oder .toml).",
    photoRawUploadBtn: "Eigene Kamera-Datei laden (.xml / .json / .toml)",
    photoRawImported: (name) => `Kameraprofil „${name}“ importiert. Scanne jetzt erneut…`,
    photoRawRescanClose: "Erneut prüfen",
    photoRawNoneUnreadable: "Aktuell keine unlesbaren RAW-Dateien gemeldet — du kannst trotzdem jederzeit Profile aktualisieren oder laden.",
    photoScanningStatus: "Prüfe…",
    photoUnknownCam: "Unbekannte Kamera",
  };

  const en = {
    photoTitle: "Photo Processing",
    photoDescription: "Culls blurry & closed-eye shots, optionally edits photos locally with AI, and renames them chronologically.",
    photoTabInput: "Input",
    photoTabFilter: "Filter & Culling",
    photoTabModel: "RAW & Processing",
    photoTabNaming: "Naming & Start",
    photoSourcesTitle: "Input folders & photos",
    photoSourcesHelp: "Drag RAW & image folders or individual photos here (CR2, CR3, NEF, ARW, DNG, RAF, RW2, ORF, JPG, TIFF, HEIC…).",
    photoDropEmpty: "Drop folders or photos here — or click to browse",
    photoDropMore: "Add more folders or photos",
    photoPickSourcesBtn: "+ Add folders / files",
    photoRecursiveShort: "Subfolders",
    photoOutputTitle: "Output folder & project",
    photoOutputLabel: "Output folder",
    photoOutputPh: "Choose destination folder for exported photos…",
    photoChooseOutputBtn: "Choose folder",
    photoDefaultProjName: "Photo Processing",
    photoOverlapWarn: "Output folder is identical to an input folder — please choose a separate folder or subfolder.",
    photoSourceModeLabel: "RAW / JPEG preference",
    photoModeRawPrefer: "Prefer RAW (JPG fallback)",
    photoModeRawOnly: "RAW files only",
    photoModeJpegOnly: "JPEG / non-RAW only",
    photoModeAll: "All supported images (RAW + JPG)",
    photoDetectedCameras: "Detected cameras",
    photoAllCameras: "All cameras",
    photoCullingTitle: "Automatic culling (pre-filtering)",
    photoCullingSub: "Removes blurry shots, closed-eye portraits and picks the sharpest frame per burst group.",
    photoCullingEnable: "Automatically cull blurry shots, blinks & burst duplicates",
    photoCullSensitivity: "Strictness",
    photoSensSoft: "Soft (keeps more)",
    photoSensBalanced: "Balanced",
    photoSensStrict: "Strict (top sharpness only)",
    photoDropBlurry: "Discard blurry / shaken photos",
    photoDropBlinks: "Discard photos with closed eyes",
    photoGroupBursts: "Group bursts (keep best shot only)",
    photoMinFocus: "Minimum focus",
    photoMinFocusAuto: "Auto",
    photoRawCheckTitle: "RAW compatibility & scan",
    photoRawCheckSub: "Checks all RAW files locally on your Mac. If newer cameras are missing, fetch updates on click.",
    photoRescanBtn: "Re-check RAWs",
    photoOpenRawModalBtn: "Update RAW support…",
    photoScanPending: "Add folders or photos in step 1.",
    photoScanRunning: (done, total) => `Scanning photos & metadata… ${done}/${total}`,
    photoScanResultOk: (total, raws) => `${total} readable photos (${raws} RAWs) — ready.`,
    photoScanResultBad: (total, raws, bad) => `${total} photos scanned (${raws} RAWs), ${bad} unreadable RAW(s) detected.`,
    photoModelSectionTitle: "Processing",
    photoModelSectionSub: "Runs completely locally on your Mac — no photos leave your computer.",
    photoEngineFluxTitle: "Cull & AI photo editing",
    photoEngineFluxDesc: "Culls blurry and closed-eye shots and edits the selected photos locally on your Mac.",
    photoEngineFastTitle: "Cull only",
    photoEngineFastDesc: "Only filters out blurry shots, blinks, and burst duplicates and copies the selected original files untouched.",
    photoCullReadyBadge: "Ready",
    photoFluxReadyBadge: "AI model ready",
    photoFluxMissingBadge: "AI model not installed",
    photoFluxUnsupportedBadge: "Not compatible",
    photoFluxUnsupportedGpu: "Local AI photo editing requires an Apple Silicon Mac and is not available on this machine. Please use “Cull only” instead.",
    photoFluxUnsupportedRam: (ram) => `Local AI photo editing requires at least 16 GB RAM (detected: ${ram} GB). Please use “Cull only” instead.`,
    photoFluxUnsupportedDisk: (gb) => `The local AI photo model requires at least 6.5 GB of free disk space (available: ${gb} GB).`,
    photoFluxDownloadBtn: "Download AI model (~5.1 GB)",
    photoFluxCancelDlBtn: "Cancel download",
    photoFluxPickDirBtn: "Choose existing folder…",
    photoFluxOfflineNote: "Offline mode active — download disabled. Pick a local model folder or use “Cull only”.",
    photoFluxDlProgress: (idx, total, pct) => `Downloading AI model (${idx}/${total} · ${pct}%)…`,
    photoFluxDlDone: "Local AI model downloaded and ready.",
    photoPromptLabel: "Additional style / look (optional)",
    photoPromptPh: "e.g. Warm / film look, gentle contrast…",
    photoPromptBaseNote: "Always active automatically: natural skin tones, balanced exposure, highlight protection, and original subject preservation. Additional style notes are optional.",
    photoPresetNatural: "Natural / Editorial",
    photoPresetWarm: "Warm / Film look",
    photoPresetCrisp: "Crisp / Contrast",
    photoStrengthLabel: "Look strength",
    photoAllowCrop: "Apply smart crop / straightening",
    photoExportTiff: "Also export lossless 16-bit TIFF",
    photoNamingTitle: "Naming scheme",
    photoPrefixLabel: "Name prefix",
    photoSepLabel: "Separator",
    photoSepUnderscore: "Underscore (_)",
    photoSepDash: "Hyphen (-)",
    photoSepSpace: "Space ( )",
    photoSepNone: "None",
    photoDigitsLabel: "Digits",
    photoDigits3: "3 digits (001, 002…)",
    photoDigits4: "4 digits (0001, 0002…)",
    photoStartNumLabel: "Start number",
    photoPreviewHeading: "Preview",
    photoPreviewEmpty: "No photos scanned yet — example preview:",
    photoStartBtn: "Start photo processing",
    photoQueuedToast: (title, est) => `“${title}” queued${est ? ` · ${est}` : ""}`,
    photoEstimateLabel: (est, count, raws) => `Estimated: ${est} · ${count} photos (${raws} RAW)`,
    photoEstimateMeasuring: "Estimating processing time…",
    photoEstimateNone: "No matching photos found yet.",
    photoNeedSources: "Please select at least one photo folder or image file.",
    photoNeedOutput: "Please choose a valid output folder (must not be identical to an input folder).",
    photoNeedFluxWeights: "The local AI model is not installed yet. Please download it, select an existing folder, or switch to “Cull only”.",
    photoRawModalTitle: "Unreadable RAW files detected",
    photoRawModalSub: "These RAW files could not be decoded with the current camera profiles:",
    photoRawAutoBtn: "Search automatically for RAW updates",
    photoRawOfflineNote: "Offline mode is active — automatic RAW profile updates are blocked. Load a local XML/JSON/TOML profile or turn off Offline mode in Settings.",
    photoRawAllFailed: "All online sources failed or returned no update. Please load a custom camera definition file (.xml, .json, or .toml).",
    photoRawUploadBtn: "Load custom camera file (.xml / .json / .toml)",
    photoRawImported: (name) => `Imported camera profile “${name}”. Re-scanning…`,
    photoRawRescanClose: "Re-check now",
    photoRawNoneUnreadable: "No unreadable RAW files currently flagged — you can still update or import camera profiles anytime.",
    photoScanningStatus: "Checking…",
    photoUnknownCam: "Unknown camera",
  };

  Object.assign(I18N.de, de);
  Object.assign(I18N.en, en);

  const LOOK_PRESETS = {
    natural: {
      de: "Dezenter Editorial-Look, feiner neutraler Kontrast, natürliche Farbbalance",
      en: "Subtle editorial look, gentle neutral contrast, natural color balance",
    },
    warm: {
      de: "Warmer Analog-Film-Look, cremige Hauttöne, weicher Lichter-Übergang",
      en: "Warm analog film look, creamy skin tones, smooth highlight rolloff",
    },
    crisp: {
      de: "Klarer moderner Look, knackiger Kontrast, saubere Neutraltöne, feine Detailzeichnung",
      en: "Crisp modern look, punchy contrast, clean neutrals, crisp micro-detail clarity",
    },
  };

  const PHOTO_ICON_SVG = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="9" cy="11" r="2"/><path d="M5 17l4.2-4 3 2.8 3.2-3.4L19 17"/></svg>`;

  const photo = {
    step: 1,
    sources: [],
    outputPath: "",
    projectName: "",
    sourceMode: "raw_prefer",
    orientation: "all",
    includeNames: "",
    excludeNames: "",
    cameras: [],
    culling: {
      enabled: true,
      sensitivity: "balanced",
      dropBlurry: true,
      dropBlinks: true,
      groupBursts: true,
      minFocus: 0,
    },
    engine: "flux2_local",
    prompt: "",
    strength: 0.80,
    allowCrop: true,
    exportTiff: false,
    naming: {
      prefix: "Event",
      separator: "_",
      digits: 4,
      startNumber: 1,
    },
    scanResult: null,
    scanning: false,
    lastPromptedUnreadableKey: "",
    modelStatus: null,
    downloadingModel: false,
    estimateRevision: 0,
    estimateTimer: null,
    lastEstimate: null,
  };

  function el(id) {
    return document.getElementById(id);
  }

  function loadPrefs() {
    try {
      const raw = localStorage.getItem(PREFS_KEY);
      if (!raw) return;
      const p = JSON.parse(raw);
      let migrated = false;
      if (typeof p.outputPath === "string") photo.outputPath = p.outputPath;
      if (typeof p.sourceMode === "string") photo.sourceMode = p.sourceMode;
      if (p.culling && typeof p.culling === "object") Object.assign(photo.culling, p.culling);
      const mf = Number(photo.culling.minFocus);
      if (!Number.isFinite(mf) || mf < 0 || mf > 0.12) {
        photo.culling.minFocus = 0;
        migrated = true;
      }
      if (p.engine === "flux2_local" || p.engine === "cull_only") photo.engine = p.engine;
      else if (p.engine === "fast_local") {
        photo.engine = "cull_only";
        migrated = true;
      }
      if (typeof p.prompt === "string") photo.prompt = p.prompt;
      if (typeof p.strength === "number") photo.strength = p.strength;
      if (!Number.isFinite(photo.strength) || photo.strength < 0.2 || photo.strength > 1.0) {
        photo.strength = 0.80;
        migrated = true;
      }
      if (typeof p.allowCrop === "boolean") photo.allowCrop = p.allowCrop;
      if (typeof p.exportTiff === "boolean") photo.exportTiff = p.exportTiff;
      if (p.naming && typeof p.naming === "object") Object.assign(photo.naming, p.naming);
      if (migrated) savePrefs();
    } catch {}
  }

  function savePrefs() {
    try {
      localStorage.setItem(PREFS_KEY, JSON.stringify({
        outputPath: photo.outputPath,
        sourceMode: photo.sourceMode,
        culling: photo.culling,
        engine: photo.engine,
        prompt: photo.prompt,
        strength: photo.strength,
        allowCrop: photo.allowCrop,
        exportTiff: photo.exportTiff,
        naming: photo.naming,
      }));
    } catch {}
  }

  function splitCsvGlobs(text) {
    return String(text || "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  }

  function sourceBaseDir(src) {
    if (!src || !src.path) return "";
    const p = String(src.path).replace(/\/+$/, "");
    if (src.kind === "folder") return p;
    const idx = p.lastIndexOf("/");
    return idx > 0 ? p.slice(0, idx) : p;
  }

  function defaultOutputBaseDir() {
    const out = photo.outputPath.trim();
    if (out) return out;
    if (photo.sources.length > 0) return sourceBaseDir(photo.sources[0]);
    return "";
  }

  function suggestDefaultOutputPath() {
    if (photo.outputPath.trim() || photo.sources.length === 0) return;
    const base = sourceBaseDir(photo.sources[0]);
    if (base) {
      photo.outputPath = `${base}/Export`;
      savePrefs();
      syncDomFromState();
    }
  }

  function buildPhotoConfig() {
    return {
      sources: photo.sources,
      outputPath: photo.outputPath.trim(),
      projectName: (photo.projectName || t("photoDefaultProjName")).trim(),
      filters: {
        includeNames: splitCsvGlobs(photo.includeNames),
        excludeNames: splitCsvGlobs(photo.excludeNames),
        includeOrientations: photo.orientation === "all" ? [] : [photo.orientation],
        cameras: [...photo.cameras],
        sourceMode: photo.sourceMode,
      },
      culling: {
        enabled: Boolean(photo.culling.enabled),
        sensitivity: photo.culling.sensitivity || "balanced",
        dropBlurry: Boolean(photo.culling.dropBlurry),
        dropBlinks: Boolean(photo.culling.dropBlinks),
        groupBursts: Boolean(photo.culling.groupBursts),
        minFocus: Number.isFinite(Number(photo.culling.minFocus)) ? Math.max(0, Number(photo.culling.minFocus)) : 0,
      },
      engine: photo.engine,
      prompt: photo.prompt.trim(),
      strength: Number.isFinite(Number(photo.strength)) ? Math.min(1, Math.max(0.2, Number(photo.strength))) : 0.80,
      allowCrop: Boolean(photo.allowCrop),
      exportTiff: Boolean(photo.exportTiff),
      naming: {
        prefix: (photo.naming.prefix || "IMG").trim() || "IMG",
        separator: photo.naming.separator ?? "_",
        digits: Number(photo.naming.digits) === 3 ? 3 : 4,
        startNumber: Math.max(0, parseInt(photo.naming.startNumber, 10) || 0),
      },
      uiLanguage: state.lang === "en" ? "en" : "de",
    };
  }

  function hasExactSourceCollision() {
    const out = photo.outputPath.trim().replace(/\/+$/, "");
    if (!out) return false;
    return photo.sources.some((s) => sourceBaseDir(s) === out);
  }

  function syncDomFromState() {
    const pn = el("photo-project-name");
    if (pn && !pn.value.trim()) pn.value = photo.projectName || t("photoDefaultProjName");
    const outInp = el("photo-output-path");
    if (outInp) outInp.value = photo.outputPath || "";
    el("photo-overlap-warn")?.classList.toggle("hidden", !hasExactSourceCollision());

    const modeSel = el("photo-source-mode");
    if (modeSel) modeSel.value = photo.sourceMode;
    document.querySelectorAll("#photo-orientation-chips .chip-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.orient === photo.orientation);
    });
    if (el("photo-include-names")) el("photo-include-names").value = photo.includeNames;
    if (el("photo-exclude-names")) el("photo-exclude-names").value = photo.excludeNames;

    if (el("photo-culling-enabled")) el("photo-culling-enabled").checked = photo.culling.enabled;
    if (el("photo-cull-sensitivity")) el("photo-cull-sensitivity").value = photo.culling.sensitivity;
    if (el("photo-drop-blurry")) el("photo-drop-blurry").checked = photo.culling.dropBlurry;
    if (el("photo-drop-blinks")) el("photo-drop-blinks").checked = photo.culling.dropBlinks;
    if (el("photo-group-bursts")) el("photo-group-bursts").checked = photo.culling.groupBursts;
    const mf = Math.max(0, Number(photo.culling.minFocus) || 0);
    if (el("photo-min-focus")) el("photo-min-focus").value = String(mf);
    if (el("photo-min-focus-val")) el("photo-min-focus-val").textContent = mf <= 0 ? t("photoMinFocusAuto") : mf.toFixed(3);
    el("photo-cull-details")?.classList.toggle("is-muted", !photo.culling.enabled);

    document.querySelectorAll("[data-photo-engine]").forEach((card) => {
      card.classList.toggle("is-selected", card.dataset.photoEngine === photo.engine);
    });
    el("photo-ai-options-wrap")?.classList.toggle("hidden", photo.engine !== "flux2_local");

    if (el("photo-prompt")) el("photo-prompt").value = photo.prompt;
    if (el("photo-strength")) el("photo-strength").value = String(photo.strength);
    if (el("photo-strength-val")) el("photo-strength-val").textContent = `${Math.round(photo.strength * 100)} %`;
    if (el("photo-allow-crop")) el("photo-allow-crop").checked = photo.allowCrop;
    if (el("photo-export-tiff")) el("photo-export-tiff").checked = photo.exportTiff;

    if (el("photo-name-prefix")) el("photo-name-prefix").value = photo.naming.prefix;
    if (el("photo-name-sep")) el("photo-name-sep").value = photo.naming.separator;
    if (el("photo-name-digits")) el("photo-name-digits").value = String(photo.naming.digits);
    if (el("photo-name-start")) el("photo-name-start").value = String(photo.naming.startNumber);
  }

  function renderSources() {
    const grid = el("photo-source-grid");
    if (!grid) return;
    grid.replaceChildren();

    photo.sources.forEach((s) => {
      const card = document.createElement("div");
      card.className = "broll-source-card";

      const top = document.createElement("div");
      top.className = "broll-source-top";

      const ident = document.createElement("div");
      ident.className = "broll-source-ident";
      const ico = document.createElement("span");
      ico.className = `broll-source-icon ${s.kind === "file" ? "is-file" : ""}`;
      ico.innerHTML = s.kind === "file" ? PHOTO_ICON_SVG : (typeof SVG_ICONS !== "undefined" ? SVG_ICONS.folder : "");
      const nameEl = document.createElement("span");
      nameEl.className = "broll-source-name";
      nameEl.textContent = s.name || s.path.split("/").pop();
      nameEl.title = s.path;
      ident.append(ico, nameEl);

      const rmBtn = document.createElement("button");
      rmBtn.type = "button";
      rmBtn.className = "clip-close-btn";
      rmBtn.title = t("removeClip");
      rmBtn.innerHTML = typeof SVG_ICONS !== "undefined" ? SVG_ICONS.close : "×";
      rmBtn.addEventListener("click", () => {
        photo.sources = photo.sources.filter((x) => x.path !== s.path);
        renderSources();
        triggerScan(false);
        scheduleEstimate();
      });

      top.append(ident, rmBtn);

      const pathEl = document.createElement("div");
      pathEl.className = "broll-source-path";
      pathEl.textContent = s.path;
      pathEl.title = s.path;

      card.append(top, pathEl);

      if (s.kind === "folder") {
        const recLabel = document.createElement("label");
        recLabel.className = "broll-source-rec";
        const txt = document.createElement("span");
        txt.textContent = t("photoRecursiveShort");
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.checked = s.recursive !== false;
        cb.addEventListener("change", () => {
          s.recursive = cb.checked;
          triggerScan(false);
          scheduleEstimate();
        });
        const sw = document.createElement("span");
        sw.className = "mini-switch";
        recLabel.append(txt, cb, sw);
        card.appendChild(recLabel);
      }

      grid.appendChild(card);
    });

    const dropTile = document.createElement("button");
    dropTile.type = "button";
    dropTile.className = "broll-drop-tile" + (photo.sources.length === 0 ? " is-empty" : "");
    const plusSvg = typeof SVG_ICONS !== "undefined" ? SVG_ICONS.importPlus : "+";
    dropTile.innerHTML = `${plusSvg}<span>${photo.sources.length === 0 ? t("photoDropEmpty") : t("photoDropMore")}</span>`;
    dropTile.addEventListener("click", async () => {
      try {
        const entries = await invoke("pick_photo_sources", { title: t("photoSourcesTitle") });
        addPhotoSources(entries);
      } catch (err) {
        showToast(String(err));
      }
    });
    grid.appendChild(dropTile);

    el("photo-overlap-warn")?.classList.toggle("hidden", !hasExactSourceCollision());
  }

  function renderCameraChips() {
    const box = el("photo-camera-chips");
    if (!box) return;
    box.replaceChildren();
    const detected = photo.scanResult?.cameras || [];
    const allBtn = document.createElement("button");
    allBtn.type = "button";
    allBtn.className = `chip-btn ${photo.cameras.length === 0 ? "active" : ""}`;
    allBtn.textContent = t("photoAllCameras");
    allBtn.addEventListener("click", () => {
      photo.cameras = [];
      renderCameraChips();
      renderNamingPreview();
      scheduleEstimate();
    });
    box.appendChild(allBtn);
    for (const cam of detected) {
      const btn = document.createElement("button");
      btn.type = "button";
      const active = photo.cameras.includes(cam);
      btn.className = `chip-btn ${active ? "active" : ""}`;
      btn.textContent = cam;
      btn.addEventListener("click", () => {
        if (photo.cameras.includes(cam)) photo.cameras = photo.cameras.filter((c) => c !== cam);
        else photo.cameras = [...photo.cameras, cam];
        renderCameraChips();
        renderNamingPreview();
        scheduleEstimate();
      });
      box.appendChild(btn);
    }
  }

  function renderScanSummary() {
    const statusEl = el("photo-scan-status");
    const summaryEl = el("photo-raw-summary");
    if (!statusEl || !summaryEl) return;
    if (photo.sources.length === 0) {
      statusEl.textContent = "";
      summaryEl.textContent = t("photoScanPending");
      return;
    }
    if (photo.scanning) {
      statusEl.textContent = t("photoScanningStatus");
      return;
    }
    statusEl.textContent = "";
    const sr = photo.scanResult;
    if (!sr) {
      summaryEl.textContent = t("photoScanPending");
      return;
    }
    const total = sr.total || 0;
    const raws = sr.rawCount || 0;
    const bad = (sr.unreadableRaws || []).length;
    summaryEl.textContent = bad > 0 ? t("photoScanResultBad", total, raws, bad) : t("photoScanResultOk", total, raws);
    summaryEl.classList.toggle("is-warn", bad > 0);
  }

  function renderModelStatus() {
    const st = photo.modelStatus;
    const badge = el("photo-flux-badge");
    const dlBtn = el("photo-flux-dl-btn");
    const cancelBtn = el("photo-flux-cancel-btn");
    const pickDirBtn = el("photo-flux-pick-dir-btn");
    const offlineNote = el("photo-flux-offline-note");
    const unsupportedNote = el("photo-flux-unsupported-note");
    const fluxCard = document.querySelector('[data-photo-engine="flux2_local"]');
    const actionsRow = fluxCard?.querySelector(".photo-model-actions");

    const offline = Boolean(state.settings?.offline) || Boolean(st?.offline);
    const supported = st ? Boolean(st.modelSupported) : true;
    const ready = Boolean(st?.modelReady) && supported;

    if (!supported && photo.engine === "flux2_local") {
      photo.engine = "cull_only";
      savePrefs();
      syncDomFromState();
      scheduleEstimate();
    }

    fluxCard?.classList.toggle("is-disabled", !supported);
    if (badge) {
      badge.textContent = !supported
        ? t("photoFluxUnsupportedBadge")
        : ready
        ? t("photoFluxReadyBadge")
        : t("photoFluxMissingBadge");
      badge.classList.toggle("is-ready", ready);
    }

    if (actionsRow) actionsRow.classList.toggle("hidden", !supported || ready);
    if (dlBtn) {
      dlBtn.disabled = !supported || offline || photo.downloadingModel;
      dlBtn.classList.toggle("hidden", !supported || ready);
    }
    if (pickDirBtn) {
      pickDirBtn.classList.toggle("hidden", !supported || ready || photo.downloadingModel);
    }
    if (cancelBtn) {
      cancelBtn.classList.toggle("hidden", !photo.downloadingModel);
    }

    if (unsupportedNote) {
      if (!supported && st) {
        const reason = st.unsupportedReason;
        unsupportedNote.textContent =
          reason === "ram"
            ? t("photoFluxUnsupportedRam", st.ramGb || 8)
            : reason === "disk"
            ? t("photoFluxUnsupportedDisk", st.freeDiskGb || 0)
            : t("photoFluxUnsupportedGpu");
        unsupportedNote.classList.remove("hidden");
      } else {
        unsupportedNote.classList.add("hidden");
      }
    }

    if (offlineNote) {
      offlineNote.classList.toggle("hidden", !offline || !supported || ready);
    }

    el("photo-flux-config-wrap")?.classList.toggle("hidden", supported && ready);
    el("photo-ai-options-wrap")?.classList.toggle("hidden", photo.engine !== "flux2_local");
  }

  function sourceExtOf(item) {
    const name = String(item?.name || item?.path || "");
    const dot = name.lastIndexOf(".");
    if (dot >= 0 && dot < name.length - 1) return name.slice(dot);
    return ".jpg";
  }

  function formatOutputFilename(idxOffset, item) {
    const prefix = (photo.naming.prefix || "IMG").trim() || "IMG";
    const sep = photo.naming.separator ?? "_";
    const digits = Number(photo.naming.digits) === 3 ? 3 : 4;
    const startNum = Math.max(0, parseInt(photo.naming.startNumber, 10) || 0);
    const num = String(startNum + idxOffset).padStart(digits, "0");
    const ext = photo.engine === "cull_only" ? sourceExtOf(item) : ".jpg";
    return `${prefix}${sep}${num}${ext}`;
  }

  function filteredScanItems() {
    const items = photo.scanResult?.items || [];
    return items.filter((it) => {
      if (photo.cameras.length > 0 && !photo.cameras.includes(it.camera || "")) return false;
      if (photo.orientation !== "all" && it.orientation && it.orientation !== photo.orientation) return false;
      return true;
    });
  }

  function renderNamingPreview() {
    const list = el("photo-naming-preview");
    const head = el("photo-preview-heading");
    if (!list) return;
    list.replaceChildren();
    const items = filteredScanItems()
      .slice()
      .sort((a, b) => (a.captured ?? a.captureTs ?? 0) - (b.captured ?? b.captureTs ?? 0) || String(a.name).localeCompare(String(b.name)));
    if (head) head.textContent = items.length ? t("photoPreviewHeading") : t("photoPreviewEmpty");

    const sample = items.length
      ? items.slice(0, 8)
      : [
          { name: "DSC0102.ARW", captureText: "2026-10-04 09:12:04" },
          { name: "DSC0105.ARW", captureText: "2026-10-04 09:14:21" },
          { name: "IMG_4410.CR3", captureText: "2026-10-04 10:02:55" },
        ];
    sample.forEach((it, idx) => {
      const row = document.createElement("div");
      row.className = "photo-preview-row";
      const left = document.createElement("span");
      left.className = "photo-prev-src";
      const cap = it.captureText || it.captureLabel || "";
      left.textContent = `${it.name}${cap ? ` · ${cap}` : ""}`;
      const arrow = document.createElement("span");
      arrow.className = "photo-prev-arrow";
      arrow.textContent = "→";
      const right = document.createElement("code");
      right.className = "photo-prev-dst";
      const tiffNote = photo.engine === "flux2_local" && photo.exportTiff ? " + .tiff" : "";
      right.textContent = formatOutputFilename(idx, it) + tiffNote;
      row.append(left, arrow, right);
      list.appendChild(row);
    });
  }

  function setEstimateText(text) {
    document.querySelectorAll(".photo-estimate").forEach((node) => {
      node.textContent = text;
    });
  }

  function scheduleEstimate() {
    clearTimeout(photo.estimateTimer);
    if (photo.sources.length === 0) {
      photo.lastEstimate = null;
      setEstimateText("");
      return;
    }
    setEstimateText(t("photoEstimateMeasuring"));
    photo.estimateTimer = setTimeout(refreshEstimate, 180);
  }

  async function refreshEstimate() {
    if (photo.sources.length === 0) {
      setEstimateText("");
      return;
    }
    const rev = ++photo.estimateRevision;
    try {
      const res = await invoke("estimate_photo", { config: buildPhotoConfig() });
      if (rev !== photo.estimateRevision) return;
      photo.lastEstimate = res;
      if (!res || !res.fileCount) {
        setEstimateText(t("photoEstimateNone"));
      } else {
        const estText = typeof formatEtaDuration === "function" ? formatEtaDuration(res.estimatedSeconds || 5) : `${Math.round(res.estimatedSeconds || 5)} s`;
        setEstimateText(t("photoEstimateLabel", estText, res.fileCount, res.rawCount || 0));
      }
    } catch {
      if (rev === photo.estimateRevision) setEstimateText("");
    }
  }

  async function refreshModelStatus() {
    try {
      photo.modelStatus = await invoke("photo_model_status");
    } catch {
      photo.modelStatus = null;
    }
    renderModelStatus();
  }

  function renderRawModal(unreadable) {
    const list = el("photo-raw-list");
    if (list) {
      list.replaceChildren();
      if (unreadable.length === 0) {
        const row = document.createElement("div");
        row.className = "photo-raw-row";
        row.textContent = t("photoRawNoneUnreadable");
        list.appendChild(row);
      } else {
        for (const item of unreadable) {
          const row = document.createElement("div");
          row.className = "photo-raw-row";
          const title = document.createElement("strong");
          title.textContent = item.name || item.path;
          const meta = document.createElement("small");
          const cam = item.camera || [item.make, item.model].filter(Boolean).join(" ") || t("photoUnknownCam");
          meta.textContent = `${cam} · ${item.error || "RAW decode failed"}`;
          row.append(title, meta);
          list.appendChild(row);
        }
      }
    }
    const offline = Boolean(state.settings?.offline);
    const autoBtn = el("btn-photo-raw-auto-update");
    if (autoBtn) autoBtn.disabled = offline;
    el("photo-raw-offline-note")?.classList.toggle("hidden", !offline);
    el("photo-raw-all-failed")?.classList.add("hidden");
  }

  function openRawModal() {
    const dlg = el("photo-raw-modal");
    if (!dlg) return;
    renderRawModal(photo.scanResult?.unreadableRaws || []);
    if (!dlg.open) dlg.showModal();
  }

  async function triggerScan(userInitiated) {
    if (photo.sources.length === 0) {
      photo.scanResult = null;
      photo.scanning = false;
      renderScanSummary();
      renderCameraChips();
      renderNamingPreview();
      return;
    }
    photo.scanning = true;
    renderScanSummary();
    try {
      const res = await invoke("photo_scan", { sources: photo.sources, sourceMode: photo.sourceMode });
      photo.scanResult = res;
      photo.scanning = false;
      renderScanSummary();
      renderCameraChips();
      renderNamingPreview();
      const bad = res?.unreadableRaws || [];
      if (bad.length > 0) {
        const key = bad.map((b) => b.path).join("|");
        if (userInitiated || key !== photo.lastPromptedUnreadableKey) {
          photo.lastPromptedUnreadableKey = key;
          openRawModal();
        }
      }
    } catch (err) {
      photo.scanning = false;
      renderScanSummary();
      if (userInitiated) showToast(String(err));
    }
  }

  function setStep(step) {
    photo.step = Math.max(1, Math.min(4, step));
    for (let i = 1; i <= 4; i++) {
      el(`photo-pane-${i}`)?.classList.toggle("hidden", i !== photo.step);
    }
    document.querySelectorAll("[data-photo-step]").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.photoStep) === photo.step);
    });
    if (photo.step === 3) {
      refreshModelStatus();
      if (photo.sources.length > 0 && !photo.scanResult && !photo.scanning) triggerScan(false);
    }
    if (photo.step === 4) {
      suggestDefaultOutputPath();
      syncDomFromState();
      renderNamingPreview();
      refreshEstimate();
    }
  }

  function addPhotoSources(entries) {
    if (!Array.isArray(entries) || entries.length === 0) return 0;
    let added = 0;
    for (const e of entries) {
      if (!e || !e.path) continue;
      if (!photo.sources.some((x) => x.path === e.path)) {
        photo.sources.push({
          id: e.id || String(Date.now() + Math.random()),
          path: e.path,
          name: e.name || e.path.split("/").pop(),
          kind: e.kind === "file" ? "file" : "folder",
          recursive: e.recursive !== false,
        });
        added++;
      }
    }
    if (added > 0) {
      suggestDefaultOutputPath();
      renderSources();
      triggerScan(false);
      scheduleEstimate();
    }
    return added;
  }

  async function startPhotoJob() {
    if (photo.sources.length === 0) {
      showToast(t("photoNeedSources"));
      setStep(1);
      return;
    }
    if (!photo.outputPath.trim() || hasExactSourceCollision()) {
      showToast(t("photoNeedOutput"));
      setStep(4);
      return;
    }
    if (photo.engine === "flux2_local" && !photo.modelStatus?.modelReady) {
      await refreshModelStatus();
      if (!photo.modelStatus?.modelReady) {
        showToast(t("photoNeedFluxWeights"), 6000);
        setStep(3);
        return;
      }
    }
    savePrefs();
    const cfg = buildPhotoConfig();
    try {
      const summary = await invoke("photo_start", { config: cfg });
      const est = summary?.estimatedTotalSecs > 0 && typeof formatEtaDuration === "function"
        ? formatEtaDuration(summary.estimatedTotalSecs)
        : "";
      showToast(t("photoQueuedToast", summary?.title || cfg.projectName, est), 4500);
      navigateTo("projects");
    } catch (err) {
      showToast(String(err), 6000);
    }
  }

  function bindEvents() {
    document.querySelectorAll("[data-photo-step]").forEach((b) => {
      b.addEventListener("click", () => setStep(Number(b.dataset.photoStep)));
    });
    el("btn-photo-next-1")?.addEventListener("click", () => setStep(2));
    el("btn-photo-prev-2")?.addEventListener("click", () => setStep(1));
    el("btn-photo-next-2")?.addEventListener("click", () => setStep(3));
    el("btn-photo-prev-3")?.addEventListener("click", () => setStep(2));
    el("btn-photo-next-3")?.addEventListener("click", () => setStep(4));
    el("btn-photo-prev-4")?.addEventListener("click", () => setStep(3));
    el("btn-photo-start")?.addEventListener("click", startPhotoJob);

    el("photo-add-sources")?.addEventListener("click", async () => {
      try {
        const res = await invoke("pick_photo_sources", { title: t("photoSourcesTitle") });
        addPhotoSources(res);
      } catch (err) { showToast(String(err)); }
    });
    el("photo-pick-output")?.addEventListener("click", async () => {
      try {
        const dir = await invoke("pick_folder", {
          title: t("photoOutputLabel"),
          defaultDir: defaultOutputBaseDir() || null,
        });
        if (dir) {
          photo.outputPath = dir;
          syncDomFromState();
          savePrefs();
          scheduleEstimate();
        }
      } catch (err) { showToast(String(err)); }
    });
    el("photo-output-path")?.addEventListener("input", (e) => {
      photo.outputPath = e.target.value;
      el("photo-overlap-warn")?.classList.toggle("hidden", !hasExactSourceCollision());
      savePrefs();
    });
    el("photo-project-name")?.addEventListener("input", (e) => {
      photo.projectName = e.target.value;
    });

    el("photo-source-mode")?.addEventListener("change", (e) => {
      photo.sourceMode = e.target.value;
      savePrefs();
      triggerScan(false);
      scheduleEstimate();
    });
    document.querySelectorAll("#photo-orientation-chips .chip-btn").forEach((b) => {
      b.addEventListener("click", () => {
        photo.orientation = b.dataset.orient || "all";
        syncDomFromState();
        renderNamingPreview();
        scheduleEstimate();
      });
    });
    el("photo-include-names")?.addEventListener("input", (e) => {
      photo.includeNames = e.target.value;
      scheduleEstimate();
    });
    el("photo-exclude-names")?.addEventListener("input", (e) => {
      photo.excludeNames = e.target.value;
      scheduleEstimate();
    });

    el("photo-culling-enabled")?.addEventListener("change", (e) => {
      photo.culling.enabled = e.target.checked;
      syncDomFromState();
      savePrefs();
      scheduleEstimate();
    });
    el("photo-cull-sensitivity")?.addEventListener("change", (e) => {
      photo.culling.sensitivity = e.target.value;
      savePrefs();
    });
    el("photo-drop-blurry")?.addEventListener("change", (e) => {
      photo.culling.dropBlurry = e.target.checked;
      savePrefs();
    });
    el("photo-drop-blinks")?.addEventListener("change", (e) => {
      photo.culling.dropBlinks = e.target.checked;
      savePrefs();
    });
    el("photo-group-bursts")?.addEventListener("change", (e) => {
      photo.culling.groupBursts = e.target.checked;
      savePrefs();
    });
    el("photo-min-focus")?.addEventListener("input", (e) => {
      const mf = Math.max(0, Number(e.target.value) || 0);
      photo.culling.minFocus = mf;
      if (el("photo-min-focus-val")) el("photo-min-focus-val").textContent = mf <= 0 ? t("photoMinFocusAuto") : mf.toFixed(3);
      savePrefs();
    });

    el("btn-photo-rescan")?.addEventListener("click", () => triggerScan(true));
    el("btn-photo-open-raw-modal")?.addEventListener("click", openRawModal);

    document.querySelectorAll("[data-photo-engine]").forEach((card) => {
      card.addEventListener("click", (e) => {
        if (e.target.closest("button")) return;
        const chosen = card.dataset.photoEngine;
        if (chosen === "flux2_local" && photo.modelStatus && !photo.modelStatus.modelSupported) {
          return;
        }
        photo.engine = chosen === "cull_only" ? "cull_only" : "flux2_local";
        syncDomFromState();
        renderModelStatus();
        renderNamingPreview();
        savePrefs();
        scheduleEstimate();
      });
    });

    el("photo-flux-dl-btn")?.addEventListener("click", async () => {
      photo.downloadingModel = true;
      renderModelStatus();
      el("photo-flux-progress-wrap")?.classList.remove("hidden");
      try {
        photo.modelStatus = await invoke("photo_download_model");
        showToast(t("photoFluxDlDone"));
      } catch (err) {
        showToast(String(err), 6000);
      } finally {
        photo.downloadingModel = false;
        el("photo-flux-progress-wrap")?.classList.add("hidden");
        renderModelStatus();
      }
    });
    el("photo-flux-cancel-btn")?.addEventListener("click", () => {
      invoke("photo_cancel_model_download").catch(() => {});
    });
    el("photo-flux-pick-dir-btn")?.addEventListener("click", async () => {
      try {
        const dir = await invoke("pick_folder", { title: t("photoFluxPickDirBtn") });
        if (dir) {
          photo.modelStatus = await invoke("photo_set_model_dir", { dir });
          renderModelStatus();
        }
      } catch (err) {
        showToast(String(err), 6000);
      }
    });

    document.querySelectorAll("[data-photo-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = LOOK_PRESETS[btn.dataset.photoPreset];
        if (!preset) return;
        photo.prompt = state.lang === "en" ? preset.en : preset.de;
        if (el("photo-prompt")) el("photo-prompt").value = photo.prompt;
        savePrefs();
      });
    });
    el("photo-prompt")?.addEventListener("input", (e) => {
      photo.prompt = e.target.value;
      savePrefs();
    });
    el("photo-strength")?.addEventListener("input", (e) => {
      photo.strength = Number.isFinite(Number(e.target.value)) ? Number(e.target.value) : 0.80;
      if (el("photo-strength-val")) el("photo-strength-val").textContent = `${Math.round(photo.strength * 100)} %`;
      savePrefs();
    });
    el("photo-allow-crop")?.addEventListener("change", (e) => {
      photo.allowCrop = e.target.checked;
      savePrefs();
    });
    el("photo-export-tiff")?.addEventListener("change", (e) => {
      photo.exportTiff = e.target.checked;
      savePrefs();
      renderNamingPreview();
      scheduleEstimate();
    });

    el("photo-name-prefix")?.addEventListener("input", (e) => {
      photo.naming.prefix = e.target.value;
      savePrefs();
      renderNamingPreview();
    });
    el("photo-name-sep")?.addEventListener("change", (e) => {
      photo.naming.separator = e.target.value;
      savePrefs();
      renderNamingPreview();
    });
    el("photo-name-digits")?.addEventListener("change", (e) => {
      photo.naming.digits = Number(e.target.value) === 3 ? 3 : 4;
      savePrefs();
      renderNamingPreview();
    });
    el("photo-name-start")?.addEventListener("input", (e) => {
      photo.naming.startNumber = Math.max(0, parseInt(e.target.value, 10) || 0);
      savePrefs();
      renderNamingPreview();
    });

    // RAW compatibility updater modal buttons
    el("btn-photo-raw-auto-update")?.addEventListener("click", async () => {
      const btn = el("btn-photo-raw-auto-update");
      const srcBox = el("photo-raw-sources");
      const fb = el("photo-raw-modal-feedback");
      if (btn) btn.disabled = true;
      if (srcBox) srcBox.replaceChildren();
      if (fb) fb.textContent = "";
      el("photo-raw-all-failed")?.classList.add("hidden");
      try {
        const res = await invoke("photo_update_raw_support");
        if (srcBox && Array.isArray(res?.sources)) {
          for (const s of res.sources) {
            const row = document.createElement("div");
            row.className = `photo-raw-source-row ${s.ok ? "is-ok" : "is-fail"}`;
            row.textContent = `${s.ok ? "✓" : "✕"} ${s.name}: ${s.detail || ""}`;
            srcBox.appendChild(row);
          }
        }
        if (res?.allFailed) {
          el("photo-raw-all-failed")?.classList.remove("hidden");
        }
        await triggerScan(true);
      } catch (err) {
        if (fb) fb.textContent = String(err);
      } finally {
        if (btn) btn.disabled = Boolean(state.settings?.offline);
      }
    });

    el("btn-photo-raw-upload")?.addEventListener("click", async () => {
      const fb = el("photo-raw-modal-feedback");
      try {
        const filePath = await invoke("pick_raw_profile_file", { title: t("photoRawUploadBtn") });
        if (!filePath) return;
        const res = await invoke("photo_import_raw_profile", { path: filePath });
        if (fb) fb.textContent = t("photoRawImported", res?.fileName || filePath.split("/").pop());
        await triggerScan(true);
      } catch (err) {
        if (fb) fb.textContent = String(err);
      }
    });

    el("btn-photo-raw-rescan")?.addEventListener("click", async () => {
      await triggerScan(true);
      if ((photo.scanResult?.unreadableRaws || []).length === 0) {
        el("photo-raw-modal")?.close();
      }
    });
    el("btn-photo-raw-close")?.addEventListener("click", () => el("photo-raw-modal")?.close());

    if (window.__TAURI__?.event?.listen) {
      const listenEv = window.__TAURI__.event.listen;
      listenEv("photo-scan", (ev) => {
        const p = ev?.payload;
        if (!p || !photo.scanning) return;
        const statusEl = el("photo-scan-status");
        if (statusEl && p.total) statusEl.textContent = t("photoScanRunning", p.done || 0, p.total);
      });
      listenEv("photo-model-progress", (ev) => {
        const p = ev?.payload;
        if (!p) return;
        const fill = el("photo-flux-progress-fill");
        const text = el("photo-flux-progress-text");
        const pct = Math.max(0, Math.min(100, Math.round(Number(p.percent) || 0)));
        if (fill) fill.style.width = `${pct}%`;
        if (text) text.textContent = t("photoFluxDlProgress", p.fileIndex || 1, p.totalFiles || 3, pct);
      });
      listenEv("photo-raw-update-progress", (ev) => {
        const p = ev?.payload;
        const fb = el("photo-raw-modal-feedback");
        if (fb && p?.message) fb.textContent = p.message;
      });
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    loadPrefs();
    bindEvents();
    syncDomFromState();
    renderSources();
    renderCameraChips();
    renderScanSummary();
    refreshModelStatus();
  });

  window.photoEditorOnEnter = () => {
    syncDomFromState();
    renderSources();
    refreshModelStatus();
    renderNamingPreview();
    if (photo.sources.length > 0) scheduleEstimate();
  };
  window.photoEditorAddSources = addPhotoSources;
  window.photoEditorRefreshModelStatus = refreshModelStatus;
  window.photoEditorRefreshI18n = () => {
    syncDomFromState();
    renderSources();
    renderCameraChips();
    renderScanSummary();
    renderModelStatus();
    renderNamingPreview();
    if (photo.sources.length > 0) scheduleEstimate();
  };
})();
