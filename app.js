// Loads the project's Python modules into Pyodide and runs main.py in the tab.
// Nothing here reimplements the models: app.js only ships files into the
// virtual filesystem, tracks which stage is running, and renders the metrics
// and Matplotlib charts Python returns.
(() => {
  "use strict";

  const PYODIDE_VERSION = "0.29.3";
  const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
  const MODULES = [
    "data_preprocessing.py",
    "knn_model.py",
    "perceptron_model.py",
    "naive_bayes_model.py",
    "metrics.py",
    "main.py",
    "runner.py",
  ];
  const BUILTIN_CSV = "POLDYNASTY_ATENEO_DATASET-Data.csv";
  const FS_DIR = "/home/pyodide";
  const BOOT_TIMEOUT_MS = 180000;

  // Printed markers in main.py / runner.py mapped to the five stages shown in the page.
  const PHASES = [
    ["LOADING AND PREPARING", "prep"],
    ["k-NEAREST NEIGHBORS", "knn"],
    ["AVERAGED PERCEPTRON", "perceptron"],
    ["CATEGORICAL NAIVE BAYES", "nb"],
    ["BUILDING CHARTS", "charts"],
  ];

  const els = {
    status: document.getElementById("status"),
    run: document.getElementById("run"),
    rows: document.getElementById("rows"),
    file: document.getElementById("file"),
    fileBtn: document.querySelector(".file-btn"),
    resetData: document.getElementById("reset-data"),
    datasetName: document.getElementById("dataset-name"),
    steps: document.getElementById("steps"),
    stepItems: Array.from(document.querySelectorAll("#steps li")),
    summaryMeta: document.getElementById("summary-meta"),
    empty: document.getElementById("empty"),
    tableWrap: document.getElementById("table-wrap"),
    resultsBody: document.querySelector("#results tbody"),
    charts: document.getElementById("charts"),
    runLabel: document.querySelector("#run .btn-label"),
    tabs: Array.from(document.querySelectorAll('.tabs [role="tab"]')),
    panels: Array.from(document.querySelectorAll('main [role="tabpanel"]')),
  };

  let pyodide = null;
  let ready = false;
  let running = false;
  let dataset = { label: BUILTIN_CSV, path: `${FS_DIR}/${BUILTIN_CSV}` };
  let lineBuffer = "";
  let bootedAt = 0;
  const emptyCopy = els.empty ? els.empty.textContent : "";

  // ------------------------------------------------------------------- tabs

  function activateTab(tabName, updateHash = false) {
    if (!els.tabs.length) return;
    const match = els.tabs.find((t) => t.dataset.tab === tabName) || els.tabs[0];
    const targetId = match.getAttribute("aria-controls");

    for (const tab of els.tabs) {
      const selected = tab === match;
      tab.setAttribute("aria-selected", selected ? "true" : "false");
      tab.tabIndex = selected ? 0 : -1;
    }

    for (const panel of els.panels) {
      panel.hidden = panel.id !== targetId;
    }

    if (updateHash && history.replaceState) {
      const hash = match.dataset.tab === "home" ? "#home" : `#${match.dataset.tab}`;
      history.replaceState(null, "", hash);
    }
  }

  function initTabs() {
    if (!els.tabs.length) return;

    els.tabs.forEach((tab, idx) => {
      tab.addEventListener("click", () => {
        activateTab(tab.dataset.tab, true);
      });
      tab.addEventListener("keydown", (event) => {
        if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
        event.preventDefault();
        const dir = event.key === "ArrowRight" ? 1 : -1;
        const next = els.tabs[(idx + dir + els.tabs.length) % els.tabs.length];
        activateTab(next.dataset.tab, true);
        next.focus();
      });
    });

    const initial = location.hash ? location.hash.slice(1) : "home";
    activateTab(initial, false);

    window.addEventListener("hashchange", () => {
      const name = location.hash ? location.hash.slice(1) : "home";
      activateTab(name, false);
    });
  }

  // ----------------------------------------------------------------- status

  function setStatus(state, text) {
    if (!els.status) return;
    els.status.dataset.state = state;
    els.status.textContent = text;
  }

  function setBusy(busy, label) {
    const disabled = busy || !ready;
    if (els.run) els.run.disabled = disabled;
    if (els.rows) els.rows.disabled = disabled;
    if (els.file) els.file.disabled = disabled;
    if (els.fileBtn) els.fileBtn.classList.toggle("is-disabled", disabled);
    if (els.runLabel) els.runLabel.textContent = label || (busy ? "Running…" : "Run models");
  }

  // ---------------------------------------------------------------- stages

  function resetSteps() {
    for (const item of els.stepItems) item.dataset.state = "pending";
    if (els.steps) els.steps.hidden = false;
  }

  function setStep(name) {
    const index = els.stepItems.findIndex((item) => item.dataset.step === name);
    if (index < 0) return;
    els.stepItems.forEach((item, i) => {
      item.dataset.state = i < index ? "done" : i === index ? "active" : "pending";
    });
  }

  function finishSteps() {
    for (const item of els.stepItems) item.dataset.state = "done";
  }

  function failStep() {
    const active = els.stepItems.find((item) => item.dataset.state === "active");
    if (active) active.dataset.state = "error";
  }

  // main.py writes to stdout; the page turns those lines into stage updates
  // instead of showing raw console output.
  function consumeOutput(text) {
    lineBuffer += String(text);
    const lines = lineBuffer.split("\n");
    lineBuffer = lines.pop();
    for (const line of lines) {
      const marker = PHASES.find(([needle]) => line.includes(needle));
      if (marker) setStep(marker[1]);
    }
  }

  // ------------------------------------------------------------ pyodide boot

  function loadRuntimeScript() {
    return new Promise((resolve, reject) => {
      if (window.loadPyodide) return resolve();
      const script = document.createElement("script");
      script.src = `${PYODIDE_URL}pyodide.js`;
      script.onload = () => resolve();
      script.onerror = () => reject(new Error("Could not reach the Pyodide CDN."));
      document.head.appendChild(script);
    });
  }

  async function fetchFile(path, label) {
    const res = await fetch(path);
    if (!res.ok) throw new Error(`Could not fetch ${label} (HTTP ${res.status}).`);
    return res;
  }

  async function copyModules() {
    for (const name of MODULES) {
      const res = await fetchFile(name, name);
      pyodide.FS.writeFile(`${FS_DIR}/${name}`, await res.text());
    }
  }

  async function installDataset(path, url) {
    const res = await fetchFile(url, url);
    const data = new Uint8Array(await res.arrayBuffer());
    pyodide.FS.writeFile(path, data);
    return data.length;
  }

  async function boot() {
    bootedAt = Date.now();
    if (location.protocol === "file:") {
      setStatus("error", "Needs a web server");
      showError(
        "This page was opened as a local file, so the browser blocks the Python files it needs. " +
        "Run `python3 -m http.server 8000` in the project folder and open http://localhost:8000."
      );
      if (els.runLabel) els.runLabel.textContent = "Unavailable";
      return;
    }
    try {
      if (els.runLabel) els.runLabel.textContent = "Loading…";
      if (els.empty) els.empty.textContent = "Waiting for the Python runtime to finish loading…";
      setStatus("loading", "Loading Python runtime…");
      await loadRuntimeScript();

      setStatus("loading", "Loading Python, NumPy & Matplotlib…");
      pyodide = await loadPyodide({ indexURL: PYODIDE_URL });
      await pyodide.loadPackage(["numpy", "matplotlib"]);

      setStatus("loading", "Copying project files…");
      await copyModules();
      pyodide.runPython(
        "import sys\n" +
        `if ${JSON.stringify(FS_DIR)} not in sys.path:\n    sys.path.insert(0, ${JSON.stringify(FS_DIR)})\n`
      );
      pyodide.globals.set("__emit", (text) => consumeOutput(text));

      setStatus("loading", "Downloading dataset (5.8 MB)…");
      await installDataset(dataset.path, BUILTIN_CSV);

      ready = true;
      setBusy(false);
      if (els.empty) els.empty.textContent = emptyCopy;
      setStatus("ready", "Ready");
    } catch (err) {
      setStatus("error", "Could not start");
      if (els.runLabel) els.runLabel.textContent = "Unavailable";
      showError(
        `${err && err.message ? err.message : String(err)} ` +
        "Reload the page, and check that this browser can reach cdn.jsdelivr.net."
      );
    }
  }

  // A stalled boot would otherwise leave the run button disabled forever.
  setInterval(() => {
    if (ready || !bootedAt || running) return;
    if (Date.now() - bootedAt < BOOT_TIMEOUT_MS) return;
    if (els.status && els.status.dataset.state === "error") return;
    setStatus("error", "Loading timed out");
    if (els.runLabel) els.runLabel.textContent = "Unavailable";
    showError(
      "The Python runtime did not finish loading. Check your connection, then hard-reload " +
      "this page (Cmd/Ctrl + Shift + R)."
    );
  }, 5000);

  // ------------------------------------------------------------------- runs

  async function runModels() {
    if (!ready || running) return;
    const limit = Number(els.rows.value);

    running = true;
    setBusy(true);
    setStatus("running", `Running ${limit.toLocaleString()} rows…`);
    resetSteps();
    setStep("prep");
    lineBuffer = "";
    if (els.charts) {
      els.charts.hidden = true;
      els.charts.replaceChildren();
    }
    if (els.empty) {
      els.empty.hidden = false;
      els.empty.textContent = "Running… the first stage also loads and encodes the dataset.";
    }

    // Yield a frame so the UI paints the active step before Pyodide computes.
    await new Promise((resolve) => setTimeout(resolve, 30));

    try {
      const json = await pyodide.runPythonAsync(
        `import runner\nrunner.run(${JSON.stringify(dataset.path)}, ${limit}, 5)`
      );
      const data = JSON.parse(json);
      if (!data.ok) {
        failStep();
        setStatus("error", "Run failed");
        showError(lastErrorLine(data.error));
      } else {
        finishSteps();
        renderResults(data);
        setStatus("ready", `Done in ${data.seconds.toFixed(1)}s`);
      }
    } catch (err) {
      failStep();
      setStatus("error", "Run failed");
      showError(err && err.message ? err.message : String(err));
    } finally {
      running = false;
      setBusy(false);
    }
  }

  function lastErrorLine(traceback) {
    const lines = String(traceback || "").trim().split("\n");
    return lines[lines.length - 1] || "Unknown error";
  }

  function showError(message) {
    if (els.steps) els.steps.hidden = true;
    if (els.tableWrap) els.tableWrap.hidden = true;
    if (els.charts) els.charts.hidden = true;
    if (els.empty) {
      els.empty.hidden = false;
      els.empty.textContent = `The run stopped: ${message}`;
    }
    if (els.summaryMeta) els.summaryMeta.textContent = "Run failed";
  }

  function cell(text, className) {
    const td = document.createElement("td");
    td.textContent = text;
    if (className) td.className = className;
    return td;
  }

  function renderResults(data) {
    const bestF1 = Math.max(...data.results.map((r) => r.f1));
    const frag = document.createDocumentFragment();

    for (const r of data.results) {
      const tr = document.createElement("tr");
      if (r.f1 === bestF1) tr.className = "best";
      tr.append(
        cell(r.name),
        cell(r.accuracy.toFixed(2)),
        cell(r.precision.toFixed(2)),
        cell(r.recall.toFixed(2)),
        cell(r.f1.toFixed(2)),
        cell(String(r.tp)),
        cell(String(r.fp)),
        cell(String(r.fn)),
        cell(String(r.tn))
      );
      frag.append(tr);
    }

    const baselineRow = document.createElement("tr");
    baselineRow.className = "baseline";
    baselineRow.append(
      cell("Majority baseline"),
      cell(data.baseline.toFixed(2)),
      ...Array.from({ length: 7 }, () => cell("—"))
    );
    frag.append(baselineRow);

    els.resultsBody.replaceChildren(frag);
    els.empty.hidden = true;
    els.tableWrap.hidden = false;
    els.summaryMeta.textContent =
      `${data.rows ? data.rows.toLocaleString() : "all"} rows · 5 folds · ` +
      `${data.seconds.toFixed(1)}s · best F1 ${bestF1.toFixed(2)}%`;

    if (els.charts) {
      if (data.charts && data.charts.length) {
        const chartFrag = document.createDocumentFragment();
        for (const ch of data.charts) {
          const fig = document.createElement("figure");
          fig.className = "chart-card";
          const img = document.createElement("img");
          img.src = ch.image;
          img.alt = ch.title || "Evaluation chart";
          fig.append(img);
          chartFrag.append(fig);
        }
        els.charts.replaceChildren(chartFrag);
        els.charts.hidden = false;
      } else {
        els.charts.replaceChildren();
        els.charts.hidden = true;
      }
    }
  }

  // --------------------------------------------------------------- datasets

  async function useUploadedFile(file) {
    if (!ready || !file) return;
    setBusy(true, "Loading…");
    setStatus("loading", `Reading ${file.name}…`);
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      pyodide.FS.writeFile(`${FS_DIR}/uploaded.csv`, bytes);
      dataset = { label: file.name, path: `${FS_DIR}/uploaded.csv` };
      if (els.datasetName) {
        els.datasetName.textContent = file.name;
        els.datasetName.title = file.name;
      }
      if (els.resetData) els.resetData.hidden = false;
      if (els.summaryMeta) els.summaryMeta.textContent = `Dataset: ${file.name}`;
      setStatus("ready", "Ready");
    } catch (err) {
      setStatus("error", "Upload failed");
      showError(err && err.message ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function useBuiltinDataset() {
    if (!ready) return;
    setBusy(true, "Restoring…");
    setStatus("loading", "Restoring built-in dataset…");
    try {
      const builtinPath = `${FS_DIR}/${BUILTIN_CSV}`;
      if (dataset.path !== builtinPath) await installDataset(builtinPath, BUILTIN_CSV);
      dataset = { label: BUILTIN_CSV, path: builtinPath };
      if (els.datasetName) els.datasetName.textContent = BUILTIN_CSV;
      if (els.resetData) els.resetData.hidden = true;
      if (els.summaryMeta) els.summaryMeta.textContent = "No run yet.";
      setStatus("ready", "Ready");
    } catch (err) {
      setStatus("error", "Could not restore data");
      showError(err && err.message ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  // ------------------------------------------------------------------ wiring

      initTabs();

      if (els.run) els.run.addEventListener("click", runModels);
      if (els.file) {
        els.file.addEventListener("change", (event) => {
          const file = event.target.files && event.target.files[0];
          useUploadedFile(file).finally(() => {
            event.target.value = "";
          });
        });
  }
  if (els.resetData) els.resetData.addEventListener("click", useBuiltinDataset);

  boot();
})();
