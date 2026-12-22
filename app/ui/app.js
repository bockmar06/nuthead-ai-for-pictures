// Standalone shell for Nuthead AI for Pictures (DE/EN i18n, Offline toggle, drag-drop, jobs queue, legal notices)

window.I18N = {
  en: {
    brandTagline: "Open-Source RAW Culling & Color Grading · By Mario Bock",
    fullSuiteCta: "Full Nuthead AI Suite ↗",
    fullSuiteLinkText: "More video & Final Cut tools in Nuthead AI ↗",
    offlineTitle: "Block all network requests (AI weights & RAW online updates)",
    offlineLabel: "Offline",
    legalTitle: "Licenses & Legal Notices",
    legalModalTitle: "Licenses & Open-Source Notices",
    tabEditor: "Photo Pipeline",
    tabJobs: "Jobs",
    nextStep: "Next →",
    prevStep: "← Back",
    projectNameLabel: "Project name",
    orientLabel: "Orientation",
    orientAll: "All",
    orientLandscape: "Landscape",
    orientPortrait: "Portrait",
    includeNamesLabel: "Include filename patterns (optional)",
    excludeNamesLabel: "Exclude filename patterns",
    includeNamesPh: "e.g. A7*, IMG_*",
    excludeNamesPh: "e.g. *_test*, *_bak*",
    removeClip: "Remove",
    jobsHeading: "Processing Jobs",
    jobsSub: "Live progress, runtime estimates, and exported output folders.",
    backToPipeline: "← Photo Pipeline",
    jobsEmpty: "No photo processing jobs started in this session yet.",
    photoLongNote: "Takes longer: very noisy RAWs are denoised one by one, about a minute per photo. Best left running overnight.",
    jobCancel: "Cancel",
    jobOpenFolder: "Open folder",
    jobStatusRunning: "Running",
    jobStatusDone: "Completed",
    jobStatusError: "Failed",
    jobStatusCancelled: "Cancelled",
  },
  de: {
    brandTagline: "Open-Source RAW-Aussortierung & Color Grading · Von Mario Bock",
    fullSuiteCta: "Komplette Nuthead AI Suite ↗",
    fullSuiteLinkText: "Weitere Video- & Final-Cut-Tools in Nuthead AI ↗",
    offlineTitle: "Alle Netzwerkzugriffe sperren (KI-Modell & RAW-Online-Updates)",
    offlineLabel: "Offline",
    legalTitle: "Lizenzen & Hinweise",
    legalModalTitle: "Lizenzen & Open-Source-Hinweise",
    tabEditor: "Bildpipeline",
    tabJobs: "Aufträge",
    nextStep: "Weiter →",
    prevStep: "← Zurück",
    projectNameLabel: "Projektname",
    orientLabel: "Ausrichtung",
    orientAll: "Alle",
    orientLandscape: "Querformat",
    orientPortrait: "Hochformat",
    includeNamesLabel: "Dateinamen-Muster einschließen (optional)",
    excludeNamesLabel: "Dateinamen-Muster ausschließen",
    includeNamesPh: "z. B. A7*, IMG_*",
    excludeNamesPh: "z. B. *_test*, *_bak*",
    removeClip: "Entfernen",
    jobsHeading: "Verarbeitungs-Aufträge",
    jobsSub: "Live-Fortschritt, Restzeitschätzung und exportierte Zielordner.",
    backToPipeline: "← Zur Bildpipeline",
    jobsEmpty: "In dieser Sitzung wurden noch keine Foto-Aufträge gestartet.",
    photoLongNote: "Dauert länger: Stark verrauschte RAWs werden einzeln entrauscht, das braucht etwa eine Minute pro Foto. Am besten über Nacht laufen lassen.",
    jobCancel: "Abbrechen",
    jobOpenFolder: "Ordner öffnen",
    jobStatusRunning: "Läuft",
    jobStatusDone: "Fertig",
    jobStatusError: "Fehlgeschlagen",
    jobStatusCancelled: "Abgebrochen",
  },
};

window.SVG_ICONS = {
  folder: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg>`,
  close: `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 4l8 8M12 4l-8 8"/></svg>`,
  importPlus: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>`,
};

window.state = {
  lang: (navigator.language || "en").toLowerCase().startsWith("de") ? "de" : "en",
  screen: "photo",
  settings: { offline: false, language: null },
  jobs: [],
  legalCache: null,
  legalTab: "license",
};

window.t = function t(key, ...args) {
  const dict = window.I18N[window.state.lang] || window.I18N.en;
  const val = dict[key] ?? window.I18N.en[key] ?? key;
  return typeof val === "function" ? val(...args) : val;
};

window.formatEtaDuration = function formatEtaDuration(secs) {
  const s = Math.max(0, Math.round(Number(secs) || 0));
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  if (m < 60) return rem ? `${m} min ${rem} s` : `${m} min`;
  const h = Math.floor(m / 60);
  return `${h} h ${m % 60} min`;
};

window.invoke = async function invoke(cmd, args) {
  if (!window.__TAURI__?.core?.invoke) {
    throw new Error("Tauri bridge unavailable");
  }
  return await window.__TAURI__.core.invoke(cmd, args || {});
};

let toastTimer = null;
window.showToast = function showToast(msg, ms = 3600) {
  const el = document.getElementById("toast");
  if (!el) return;
  el.textContent = String(msg || "");
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), ms);
};

window.navigateTo = function navigateTo(screen) {
  window.state.screen = screen === "projects" ? "projects" : "photo";
  document.getElementById("screen-photo")?.classList.toggle("hidden", window.state.screen !== "photo");
  document.getElementById("screen-projects")?.classList.toggle("hidden", window.state.screen !== "projects");
  document.getElementById("tab-btn-new")?.classList.toggle("active", window.state.screen === "photo");
  document.getElementById("tab-btn-projects")?.classList.toggle("active", window.state.screen === "projects");
  if (window.state.screen === "projects") refreshJobs();
  else if (typeof window.photoEditorOnEnter === "function") window.photoEditorOnEnter();
};

function applyI18n() {
  document.documentElement.lang = window.state.lang;
  document.querySelectorAll("[data-i18n]").forEach((node) => {
    const key = node.dataset.i18n;
    const translated = window.t(key);
    if (typeof translated === "string") node.textContent = translated;
  });
  document.querySelectorAll("[data-i18n-ph]").forEach((node) => {
    const key = node.dataset.i18nPh;
    const translated = window.t(key);
    if (typeof translated === "string") node.placeholder = translated;
  });
  document.querySelectorAll("[data-i18n-title]").forEach((node) => {
    const key = node.dataset.i18nTitle;
    const translated = window.t(key);
    if (typeof translated === "string") node.title = translated;
  });
  document.querySelectorAll(".lang-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.lang === window.state.lang);
  });
  if (typeof window.photoEditorRefreshI18n === "function") window.photoEditorRefreshI18n();
  renderJobs();
}

function renderJobs() {
  const box = document.getElementById("jobs-list");
  const badge = document.getElementById("queue-count-badge");
  const jobs = window.state.jobs || [];
  const activeCount = jobs.filter((j) => j.status === "running").length;
  if (badge) {
    badge.textContent = String(activeCount);
    badge.classList.toggle("hidden", activeCount === 0);
  }
  if (!box) return;
  box.replaceChildren();
  if (jobs.length === 0) {
    const empty = document.createElement("div");
    empty.className = "surface-card muted-note";
    empty.textContent = window.t("jobsEmpty");
    box.appendChild(empty);
    return;
  }
  for (const job of jobs) {
    const card = document.createElement("div");
    card.className = "surface-card job-card";
    const top = document.createElement("div");
    top.className = "job-top-row";
    const title = document.createElement("strong");
    title.textContent = job.title || "Photo Job";
    const status = document.createElement("span");
    const stMap = {
      running: window.t("jobStatusRunning"),
      done: window.t("jobStatusDone"),
      error: window.t("jobStatusError"),
      cancelled: window.t("jobStatusCancelled"),
    };
    status.className = `status-badge ${job.status === "done" ? "is-ready" : job.status === "error" ? "is-warn" : ""}`;
    status.textContent = stMap[job.status] || job.status;
    top.append(title, status);

    const bar = document.createElement("div");
    bar.className = "dl-progress-bar mt-8";
    const fill = document.createElement("div");
    fill.className = "dl-progress-fill";
    const pct = Math.max(0, Math.min(100, Math.round((Number(job.progress) || 0) * 100)));
    fill.style.width = `${pct}%`;
    bar.appendChild(fill);

    const msgRow = document.createElement("div");
    msgRow.className = "job-meta-row mt-8";
    const msgSpan = document.createElement("span");
    msgSpan.className = "muted-note";
    const rem = job.status === "running" && job.estimatedRemainingSecs > 0
      ? ` · ETA ${window.formatEtaDuration(job.estimatedRemainingSecs)}`
      : "";
    msgSpan.textContent = `${job.message || ""} (${pct}%${rem})`;

    const actions = document.createElement("div");
    actions.className = "btn-group";
    if (job.status === "running") {
      const cancelBtn = document.createElement("button");
      cancelBtn.type = "button";
      cancelBtn.className = "btn-secondary";
      cancelBtn.textContent = window.t("jobCancel");
      cancelBtn.addEventListener("click", () => {
        window.invoke("cancel_job", { jobId: job.jobId }).catch(() => {});
      });
      actions.appendChild(cancelBtn);
    }
    const openTarget = job.savedFilePath || job.outputFolderPath;
    if (openTarget) {
      const openBtn = document.createElement("button");
      openBtn.type = "button";
      openBtn.className = "btn-secondary";
      openBtn.textContent = window.t("jobOpenFolder");
      openBtn.addEventListener("click", () => {
        window.invoke("open_path", { path: openTarget }).catch((e) => window.showToast(String(e)));
      });
      actions.appendChild(openBtn);
    }
    msgRow.append(msgSpan, actions);
    card.append(top, bar, msgRow);
    // Denoising takes about a minute per noisy RAW; from a forecast of 2 h on the card says why it takes so long.
    if (job.status === "running" && Number(job.estimatedRemainingSecs) >= 2 * 3600) {
      const note = document.createElement("div");
      note.className = "muted-note mt-8";
      note.textContent = window.t("photoLongNote");
      card.appendChild(note);
    }
    box.appendChild(card);
  }
}

async function refreshJobs() {
  try {
    window.state.jobs = await window.invoke("get_jobs");
    renderJobs();
  } catch {}
}

function showLegalTab(tab) {
  window.state.legalTab = tab;
  document.querySelectorAll("[data-legal-tab]").forEach((b) => {
    b.classList.toggle("active", b.dataset.legalTab === tab);
  });
  const pre = document.getElementById("legal-text");
  if (pre && window.state.legalCache) {
    pre.textContent = window.state.legalCache[tab] || "";
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  document.getElementById("tab-btn-new")?.addEventListener("click", () => window.navigateTo("photo"));
  document.getElementById("tab-btn-projects")?.addEventListener("click", () => window.navigateTo("projects"));
  document.getElementById("btn-new-from-jobs")?.addEventListener("click", () => window.navigateTo("photo"));

  document.querySelectorAll("[data-external-url]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const url = btn.dataset.externalUrl;
      if (url) window.invoke("open_external_url", { url }).catch((e) => window.showToast(String(e)));
    });
  });

  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const lang = btn.dataset.lang === "de" ? "de" : "en";
      window.state.lang = lang;
      try {
        window.state.settings = await window.invoke("set_language", { language: lang });
      } catch {}
      applyI18n();
    });
  });

  document.getElementById("chk-offline")?.addEventListener("change", async (e) => {
    try {
      window.state.settings = await window.invoke("set_offline", { offline: Boolean(e.target.checked) });
      if (typeof window.photoEditorRefreshModelStatus === "function") window.photoEditorRefreshModelStatus();
    } catch (err) {
      window.showToast(String(err));
    }
  });

  document.getElementById("btn-legal-modal")?.addEventListener("click", async () => {
    try {
      window.state.legalCache = await window.invoke("get_legal_info");
      showLegalTab(window.state.legalTab);
      document.getElementById("legal-modal")?.showModal();
    } catch (err) {
      window.showToast(String(err));
    }
  });
  document.getElementById("btn-legal-close")?.addEventListener("click", () => {
    document.getElementById("legal-modal")?.close();
  });
  document.querySelectorAll("[data-legal-tab]").forEach((b) => {
    b.addEventListener("click", () => showLegalTab(b.dataset.legalTab));
  });

  try {
    const s = await window.invoke("get_settings");
    if (s) {
      window.state.settings = s;
      const chk = document.getElementById("chk-offline");
      if (chk) chk.checked = Boolean(s.offline);
      if (s.language === "de" || s.language === "en") window.state.lang = s.language;
    }
  } catch {}
  applyI18n();

  if (window.__TAURI__?.event?.listen) {
    window.__TAURI__.event.listen("job-progress", () => refreshJobs());
    window.__TAURI__.event.listen("tauri://drag-drop", async (ev) => {
      const paths = ev?.payload?.paths || [];
      if (!paths.length || window.state.screen !== "photo") return;
      try {
        const entries = await window.invoke("inspect_photo_sources_cmd", { paths });
        if (typeof window.photoEditorAddSources === "function") window.photoEditorAddSources(entries);
      } catch {}
    });
  }
});
