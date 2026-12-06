/**
 * PS1: Parking Bay Occupancy Checker — Interactive Operator Frontend
 * Handles drag-and-drop batch uploads, demo held-out loading, live filtering,
 * instant 3-state manual label overrides, KPI recalculation, and audit export.
 */

const state = {
  items: [],
  errors: [],
  filter: "all",
  showPreprocessed: false,
};

const el = {
  dropZone: document.getElementById("drop-zone"),
  fileInput: document.getElementById("file-input"),
  loadDemoBtn: document.getElementById("load-demo-btn"),
  clearBatchBtn: document.getElementById("clear-batch-btn"),
  uploadStatus: document.getElementById("upload-status"),
  kpiOccupied: document.getElementById("kpi-occupied"),
  kpiEmpty: document.getElementById("kpi-empty"),
  kpiUncertain: document.getElementById("kpi-uncertain"),
  kpiInvalid: document.getElementById("kpi-invalid"),
  errorBanner: document.getElementById("error-banner"),
  errorCountText: document.getElementById("error-count-text"),
  errorList: document.getElementById("error-list"),
  toolbarSection: document.getElementById("toolbar-section"),
  cardsGrid: document.getElementById("cards-grid"),
  emptyState: document.getElementById("empty-state"),
  countAll: document.getElementById("count-all"),
  countOccupied: document.getElementById("count-occupied"),
  countEmpty: document.getElementById("count-empty"),
  countReview: document.getElementById("count-review"),
  toggleClaheBtn: document.getElementById("toggle-clahe-btn"),
  exportJsonBtn: document.getElementById("export-json-btn"),
  themeToggleBtn: document.getElementById("theme-toggle-btn"),
  serverStatusBadge: document.getElementById("server-status-badge"),
};

const LABEL_STYLES = {
  occupied: {
    badge: "bg-red-500/15 text-red-700 dark:text-red-300 border-red-500/30",
    bar: "bg-red-500",
    border: "border-red-200 dark:border-red-900/50",
    text: "Occupied",
  },
  empty: {
    badge: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30",
    bar: "bg-emerald-500",
    border: "border-emerald-200 dark:border-emerald-900/50",
    text: "Empty",
  },
  uncertain: {
    badge: "bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/30",
    bar: "bg-amber-500",
    border: "border-amber-300 dark:border-amber-800/70",
    text: "Uncertain",
  },
};

function initTheme() {
  const saved = localStorage.getItem("pbc_theme") || "dark";
  const isDark = saved === "dark";
  document.documentElement.classList.toggle("dark", isDark);
  el.themeToggleBtn.textContent = isDark ? "Light Mode" : "Dark Mode";
}

function toggleTheme() {
  const isDark = document.documentElement.classList.toggle("dark");
  localStorage.setItem("pbc_theme", isDark ? "dark" : "light");
  el.themeToggleBtn.textContent = isDark ? "Light Mode" : "Dark Mode";
}

async function checkServerHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error("Health check failed");
    const data = await res.json();
    if (data.status === "ok") {
      el.serverStatusBadge.innerHTML =
        '<span class="w-2 h-2 rounded-full bg-emerald-500"></span> Model Ready';
    } else {
      el.serverStatusBadge.innerHTML =
        '<span class="w-2 h-2 rounded-full bg-amber-500"></span> Weights Missing';
    }
  } catch {
    el.serverStatusBadge.innerHTML =
      '<span class="w-2 h-2 rounded-full bg-rose-500"></span> Backend Offline';
  }
}

function setLoading(isLoading, message = "") {
  el.loadDemoBtn.disabled = isLoading;
  el.loadDemoBtn.classList.toggle("opacity-60", isLoading);
  el.uploadStatus.textContent = message;
}

function applyBatchResponse(data) {
  state.items = (data.items || []).map((item) => ({
    ...item,
    originalLabel: item.label,
    currentLabel: item.label,
    corrected: false,
  }));
  state.errors = data.errors || [];
  state.filter = "all";
  renderAll();
}

async function uploadFiles(fileList) {
  const files = Array.from(fileList || []);
  if (files.length === 0) return;

  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }

  setLoading(true, `Validating and classifying ${files.length} file(s)...`);
  try {
    const res = await fetch("/api/classify-batch", {
      method: "POST",
      body: formData,
    });
    if (!res.ok) {
      throw new Error(`Server returned HTTP ${res.status}`);
    }
    const data = await res.json();
    applyBatchResponse(data);
    setLoading(
      false,
      `Processed ${data.items.length} valid bay(s) and ${data.errors.length} rejected file(s).`
    );
  } catch (err) {
    setLoading(false, `Upload failed: ${err.message}`);
  } finally {
    el.fileInput.value = "";
  }
}

async function loadDemoBatch() {
  setLoading(true, "Running held-out demo batch through validation + MobileNetV3...");
  try {
    const res = await fetch("/api/classify-demo", { method: "POST" });
    if (!res.ok) {
      throw new Error(`Server returned HTTP ${res.status}`);
    }
    const data = await res.json();
    applyBatchResponse(data);
    setLoading(
      false,
      `Loaded demo held-out batch: ${data.items.length} valid bay(s), ${data.errors.length} invalid file rejected.`
    );
  } catch (err) {
    setLoading(false, `Failed to load demo batch: ${err.message}`);
  }
}

function clearBatch() {
  state.items = [];
  state.errors = [];
  state.filter = "all";
  el.uploadStatus.textContent = "";
  renderAll();
}

function computeTotals() {
  const counts = {
    occupied: 0,
    empty: 0,
    uncertain: 0,
    invalid: state.errors.length,
    review: 0,
  };
  for (const item of state.items) {
    counts[item.currentLabel] += 1;
    if (item.currentLabel === "uncertain" || item.corrected) {
      counts.review += 1;
    }
  }
  return counts;
}

function updateSummaryAndFilters() {
  const counts = computeTotals();
  el.kpiOccupied.textContent = String(counts.occupied);
  el.kpiEmpty.textContent = String(counts.empty);
  el.kpiUncertain.textContent = String(counts.uncertain);
  el.kpiInvalid.textContent = String(counts.invalid);

  el.countAll.textContent = String(state.items.length);
  el.countOccupied.textContent = String(counts.occupied);
  el.countEmpty.textContent = String(counts.empty);
  el.countReview.textContent = String(counts.review);

  const hasContent = state.items.length > 0 || state.errors.length > 0;
  el.clearBatchBtn.classList.toggle("hidden", !hasContent);
  el.toolbarSection.classList.toggle("hidden", state.items.length === 0);
  el.emptyState.classList.toggle("hidden", hasContent);

  document.querySelectorAll(".filter-btn").forEach((btn) => {
    const active = btn.dataset.filter === state.filter;
    btn.className = active
      ? "filter-btn px-3 py-1.5 rounded-lg text-xs font-semibold bg-sky-600 text-white shadow-sm transition"
      : "filter-btn px-3 py-1.5 rounded-lg text-xs font-semibold bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700 transition";
  });
}

function renderErrors() {
  if (state.errors.length === 0) {
    el.errorBanner.classList.add("hidden");
    el.errorList.innerHTML = "";
    return;
  }

  el.errorBanner.classList.remove("hidden");
  el.errorCountText.textContent = String(state.errors.length);
  el.errorList.innerHTML = "";
  for (const err of state.errors) {
    const li = document.createElement("li");
    const strong = document.createElement("span");
    strong.className = "font-semibold";
    strong.textContent = err.filename;
    li.appendChild(strong);
    li.appendChild(document.createTextNode(`: ${err.reason}`));
    el.errorList.appendChild(li);
  }
}

function overrideLabel(itemId, newLabel) {
  const item = state.items.find((x) => x.id === itemId);
  if (!item) return;
  item.currentLabel = newLabel;
  item.corrected = item.currentLabel !== item.originalLabel;
  updateSummaryAndFilters();
  renderCards();
}

function getFilteredItems() {
  if (state.filter === "all") return state.items;
  if (state.filter === "occupied") {
    return state.items.filter((i) => i.currentLabel === "occupied");
  }
  if (state.filter === "empty") {
    return state.items.filter((i) => i.currentLabel === "empty");
  }
  if (state.filter === "review") {
    return state.items.filter((i) => i.currentLabel === "uncertain" || i.corrected);
  }
  return state.items;
}

function renderCards() {
  const filtered = getFilteredItems();
  el.cardsGrid.innerHTML = "";

  if (state.items.length > 0 && filtered.length === 0) {
    const emptyMsg = document.createElement("div");
    emptyMsg.className =
      "col-span-full rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-8 text-center text-sm text-slate-500 dark:text-slate-400";
    emptyMsg.textContent = "No bays match the selected filter.";
    el.cardsGrid.appendChild(emptyMsg);
    return;
  }

  for (const item of filtered) {
    const style = LABEL_STYLES[item.currentLabel];
    const confPct = Math.round(item.confidence * 100);
    const pOccPct = (item.p_occupied * 100).toFixed(1);
    const glarePct = Math.round((item.glare_ratio || 0) * 100);
    const imgSrc =
      state.showPreprocessed && item.preprocessed_data_url
        ? item.preprocessed_data_url
        : item.image_data_url;

    const card = document.createElement("article");
    card.className = `card-transition rounded-2xl border ${style.border} bg-white dark:bg-slate-900 overflow-hidden shadow-sm flex flex-col`;

    card.innerHTML = `
      <div class="relative bg-slate-950 aspect-square overflow-hidden">
        <img
          src="${imgSrc}"
          alt="${escapeHtml(item.filename)}"
          class="w-full h-full object-cover"
        />
        <div class="absolute top-2.5 right-2.5 flex flex-col items-end gap-1.5">
          <span class="px-2.5 py-0.5 rounded-full text-xs font-semibold border backdrop-blur-sm ${style.badge}">
            ${style.text}
          </span>
          ${
            item.corrected
              ? `<span class="px-2 py-0.5 rounded-full text-[11px] font-semibold bg-sky-600 text-white shadow">
                   Operator Corrected
                 </span>`
              : ""
          }
        </div>
        ${
          item.glare_warning
            ? `<div class="absolute bottom-2.5 left-2.5 px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-amber-500/95 text-slate-950 shadow">
                 Glare detected (${glarePct}%)
               </div>`
            : ""
        }
      </div>

      <div class="p-4 flex-1 flex flex-col justify-between gap-3">
        <div class="space-y-2">
          <div class="flex items-start justify-between gap-2">
            <h3 class="text-sm font-semibold truncate" title="${escapeHtml(item.filename)}">
              ${escapeHtml(item.filename)}
            </h3>
            <span class="text-[11px] text-slate-400 shrink-0">${escapeHtml(item.dimensions || "")}</span>
          </div>

          <div class="space-y-1">
            <div class="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
              <span>Confidence: <strong class="text-slate-800 dark:text-slate-200">${confPct}%</strong></span>
              <span>P(occ): ${pOccPct}%</span>
            </div>
            <div class="w-full h-2 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
              <div class="h-full ${style.bar} transition-all duration-200" style="width: ${confPct}%"></div>
            </div>
          </div>

          ${
            item.corrected
              ? `<p class="text-[11px] text-sky-600 dark:text-sky-400 font-medium">
                   Model predicted <code>${escapeHtml(item.originalLabel)}</code> &rarr; overridden to <code>${escapeHtml(item.currentLabel)}</code>
                 </p>`
              : ""
          }
        </div>

        <div class="pt-1">
          <p class="text-[11px] uppercase tracking-wider font-semibold text-slate-400 mb-1.5">
            Operator Label Override
          </p>
          <div class="grid grid-cols-3 rounded-xl bg-slate-100 dark:bg-slate-800 p-1 gap-1" role="group">
            ${["occupied", "empty", "uncertain"]
              .map((opt) => {
                const selected = item.currentLabel === opt;
                let activeCls =
                  "text-slate-600 dark:text-slate-300 hover:bg-white/60 dark:hover:bg-slate-700/60";
                if (selected && opt === "occupied") {
                  activeCls = "bg-red-600 text-white shadow-sm";
                } else if (selected && opt === "empty") {
                  activeCls = "bg-emerald-600 text-white shadow-sm";
                } else if (selected && opt === "uncertain") {
                  activeCls = "bg-amber-500 text-slate-950 shadow-sm";
                }
                const labelTxt = opt.charAt(0).toUpperCase() + opt.slice(1);
                return `
                  <button
                    type="button"
                    data-item-id="${item.id}"
                    data-label="${opt}"
                    class="override-btn py-1.5 px-1 rounded-lg text-xs font-semibold transition ${activeCls}"
                  >
                    ${labelTxt}
                  </button>
                `;
              })
              .join("")}
          </div>
        </div>
      </div>
    `;

    el.cardsGrid.appendChild(card);
  }

  document.querySelectorAll(".override-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      overrideLabel(btn.dataset.itemId, btn.dataset.label);
    });
  });
}

function renderAll() {
  renderErrors();
  updateSummaryAndFilters();
  renderCards();
}

function exportAuditReport() {
  const counts = computeTotals();
  const payload = {
    generated_at: new Date().toISOString(),
    totals: {
      occupied: counts.occupied,
      empty: counts.empty,
      uncertain: counts.uncertain,
      invalid: counts.invalid,
    },
    operator_overrides_count: state.items.filter((i) => i.corrected).length,
    bays: state.items.map((item) => ({
      id: item.id,
      filename: item.filename,
      final_label: item.currentLabel,
      model_predicted_label: item.originalLabel,
      operator_corrected: item.corrected,
      confidence: item.confidence,
      p_occupied: item.p_occupied,
      glare_warning: item.glare_warning,
      glare_ratio: item.glare_ratio,
    })),
    validation_errors: state.errors,
  };

  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "corrected_occupancy_report.json";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

// Event Listeners
el.themeToggleBtn.addEventListener("click", toggleTheme);
el.fileInput.addEventListener("change", (e) => uploadFiles(e.target.files));
el.loadDemoBtn.addEventListener("click", loadDemoBatch);
el.clearBatchBtn.addEventListener("click", clearBatch);
el.exportJsonBtn.addEventListener("click", exportAuditReport);

el.toggleClaheBtn.addEventListener("click", () => {
  state.showPreprocessed = !state.showPreprocessed;
  el.toggleClaheBtn.textContent = state.showPreprocessed
    ? "Preview: LAB-CLAHE View"
    : "Preview: Original Crop";
  renderCards();
});

document.querySelectorAll(".filter-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.filter = btn.dataset.filter;
    updateSummaryAndFilters();
    renderCards();
  });
});

// Drag and Drop
["dragenter", "dragover"].forEach((evt) => {
  el.dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    e.stopPropagation();
    el.dropZone.classList.add("drop-active");
  });
});

["dragleave", "drop"].forEach((evt) => {
  el.dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    e.stopPropagation();
    el.dropZone.classList.remove("drop-active");
  });
});

el.dropZone.addEventListener("drop", (e) => {
  const dt = e.dataTransfer;
  if (dt && dt.files && dt.files.length > 0) {
    uploadFiles(dt.files);
  }
});

initTheme();
checkServerHealth();
renderAll();
