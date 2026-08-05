/*
 * TAYAZ — клиент.
 *
 * Никаких внешних тайлов и CDN: MapLibre лежит локально в vendor/, подложки нет
 * принципиально — картой служит сам восстановленный слой. Это делает демо
 * полностью автономным, что и требуется на защите без интернета.
 *
 * Весь DOM собирается через createElement/textContent, без innerHTML: в узлы
 * попадают названия объектов из OpenStreetMap, то есть данные, которые мы не
 * контролируем, и подставлять их как разметку нельзя.
 */

const API = "";
const $ = (id) => document.getElementById(id);

const state = {
  meta: null,
  scenarios: [],
  scenario: null,
  level: null,
  layer: "surface",
};

const LAYER_HINTS = {
  surface:
    "Синее — вода при выбранном уровне. Охра — дно, которое обнажится по сравнению с последним наблюдённым годом.",
  bathymetry:
    "Восстановленная отметка осушения каждого пикселя: светлое — мелко, тёмное — глубоко. Ровный тёмный тон — «глубже наблюдённого диапазона»: про эти пиксели известно только, что они глубже.",
  uncertainty:
    "Полуширина полосы, внутри которой данные не различают положение отметки. Красное — там, где модели верить нельзя.",
};

const LEGENDS = {
  surface: [
    ["#1c4e7a", "вода при выбранном уровне"],
    ["#c48d4a", "осушится относительно последнего наблюдённого года"],
  ],
  bathymetry: [
    ["#e6c07a", "мелко (высокая отметка)"],
    ["#28466b", "глубоко (низкая отметка)"],
    ["#0c2242", "глубже наблюдённого диапазона"],
  ],
  uncertainty: [
    ["#3ce650", "узкая полоса — отметка определена уверенно"],
    ["#ff5050", "широкая полоса — данные не различают отметку"],
  ],
};

let map;
let busy = 0;

// --- мелкие помощники сборки DOM -------------------------------------------
function el(tag, options = {}, children = []) {
  const node = document.createElement(tag);
  if (options.text !== undefined) node.textContent = options.text;
  if (options.cls) node.className = options.cls;
  if (options.style) Object.assign(node.style, options.style);
  for (const child of children) node.append(child);
  return node;
}

function replace(target, ...nodes) {
  target.replaceChildren(...nodes);
}

function setBusy(on) {
  busy += on ? 1 : -1;
  $("loading").classList.toggle("hidden", busy <= 0);
}

async function api(path) {
  const response = await fetch(API + path);
  if (!response.ok) throw new Error(`${path} → ${response.status}`);
  return response.json();
}

function fmt(value, digits = 0) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return Number(value).toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

// --- карта ------------------------------------------------------------------
function initMap(meta) {
  const b = meta.aoi_wgs84;
  const corners = [
    [b.lon_min, b.lat_max],
    [b.lon_max, b.lat_max],
    [b.lon_max, b.lat_min],
    [b.lon_min, b.lat_min],
  ];

  map = new maplibregl.Map({
    container: "map",
    style: {
      version: 8,
      sources: {},
      layers: [{ id: "bg", type: "background", paint: { "background-color": "#0a1214" } }],
    },
    bounds: [
      [b.lon_min, b.lat_min],
      [b.lon_max, b.lat_max],
    ],
    fitBoundsOptions: { padding: 24 },
    attributionControl: false,
  });
  map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-left");
  map.addControl(
    new maplibregl.AttributionControl({
      customAttribution:
        "Landsat/USGS · DAHITI · JRC GSW · © OpenStreetMap contributors (ODbL)",
    }),
    "bottom-left"
  );

  map.on("load", async () => {
    map.addSource("model", { type: "image", url: layerUrl(), coordinates: corners });
    map.addLayer({ id: "model", type: "raster", source: "model", paint: { "raster-opacity": 1 } });

    const assets = await api("/api/assets");
    map.addSource("assets", { type: "geojson", data: assets });
    map.addLayer({
      id: "assets-dot",
      type: "circle",
      source: "assets",
      paint: {
        "circle-radius": 4,
        "circle-color": "#e9d8a6",
        "circle-stroke-width": 1,
        "circle-stroke-color": "#0d1618",
      },
    });
    map.addLayer({
      id: "assets-label",
      type: "symbol",
      source: "assets",
      layout: {
        "text-field": ["get", "name"],
        "text-size": 11,
        "text-offset": [0, 1.1],
        "text-anchor": "top",
      },
      paint: { "text-color": "#cbd8d5", "text-halo-color": "#0d1618", "text-halo-width": 1.4 },
    });

    map.on("click", onMapClick);
  });
}

function layerUrl() {
  if (state.layer === "surface") return `${API}/api/surface.png?level=${state.level.toFixed(3)}`;
  if (state.layer === "bathymetry") return `${API}/api/bathymetry.png`;
  return `${API}/api/uncertainty.png`;
}

function refreshRaster() {
  const source = map && map.getSource("model");
  if (source) source.updateImage({ url: layerUrl() });
}

async function onMapClick(event) {
  const { lng, lat } = event.lngLat;
  const result = await api(`/api/probe?lon=${lng.toFixed(5)}&lat=${lat.toFixed(5)}`);
  const box = $("probe");

  if (result.status !== "resolved") {
    replace(box, el("span", { cls: "bad", text: result.note || result.status }));
    return;
  }

  const submerged = state.level > result.drying_level_m;
  replace(
    box,
    el("b", { text: `отметка ${result.drying_level_m.toFixed(2)} м` }),
    document.createTextNode(` ± ${result.uncertainty_m.toFixed(2)}`),
    el("br"),
    document.createTextNode(
      `лет наблюдений: ${result.n_valid_years}, несогласованных: ${result.fit_errors}`
    ),
    el("br"),
    el("span", {
      cls: submerged ? "ok" : "bad",
      text: submerged
        ? "при выбранном уровне — под водой"
        : "при выбранном уровне — суша",
    })
  );
}

// --- панель -----------------------------------------------------------------
async function refreshState() {
  setBusy(true);
  try {
    const info = await api(
      `/api/state?level=${state.level.toFixed(3)}&scenario=${state.scenario}`
    );
    $("s-water").textContent = fmt(info.water_area_km2);
    const change = info.area_change_km2;
    $("s-dry").textContent = fmt(Math.abs(change));
    $("s-dry-label").textContent =
      change >= 0 ? "суши прибавилось, км²" : "воды было больше, км²";
    $("s-isl").textContent = fmt(info.islands_count);
    $("s-isl-area").textContent = fmt(info.islands_area_km2, 1);
    $("year-out").textContent = info.year ? `≈ ${info.year} год` : "год вне сценария";

    const warn = $("extrap");
    warn.classList.toggle("hidden", !info.extrapolation);
    warn.textContent = info.extrapolation_note || "";
  } finally {
    setBusy(false);
  }
}

function renderLegend() {
  const rows = LEGENDS[state.layer].map(([color, label]) =>
    el("div", {}, [
      el("i", { style: { background: color } }),
      document.createTextNode(label),
    ])
  );
  replace($("legend"), ...rows);
  $("layer-hint").textContent = LAYER_HINTS[state.layer];
}

function onLevelInput() {
  state.level = parseFloat($("level").value);
  $("level-out").textContent = `${state.level.toFixed(2)} м`;
}

function onLevelCommit() {
  if (state.layer === "surface") refreshRaster();
  refreshState();
}

async function renderValidation() {
  const box = $("validation");
  try {
    const report = await api("/api/validation");
    const holdout = report.holdout;

    const nodes = [
      document.createTextNode(
        `${holdout.holdout_years.length} лет исключены из обучения:`
      ),
      el("br"),
    ];

    for (const row of holdout.per_year) {
      nodes.push(document.createTextNode(`${row.year}: смещение `));
      nodes.push(el("b", { text: `${fmt(row.mean_shoreline_displacement_m)} м` }));
      nodes.push(
        document.createTextNode(
          `, совпадение ${(100 * row.pixel_agreement).toFixed(1)}%`
        )
      );
      nodes.push(el("br"));
    }

    nodes.push(
      el("b", { text: `среднее смещение уреза ${fmt(holdout.mean_displacement_m)} м` })
    );
    nodes.push(document.createTextNode(` при пикселе ${holdout.pixel_size_m} м`));

    const jrc = report.jrc_cross_check;
    if (jrc && jrc.mean_agreement) {
      nodes.push(el("br"));
      nodes.push(document.createTextNode("согласие с JRC GSW: "));
      nodes.push(el("b", { text: `${(100 * jrc.mean_agreement).toFixed(1)}%` }));
    }

    const etopo = report.etopo_comparison;
    if (etopo && etopo.status === "ok") {
      nodes.push(el("br"));
      nodes.push(document.createTextNode("корреляция с ETOPO1: "));
      nodes.push(el("b", { text: etopo.spearman.toFixed(2) }));
      nodes.push(document.createTextNode(" (Спирмен)"));
    }

    replace(box, ...nodes);
  } catch {
    replace(
      box,
      el("span", {
        cls: "bad",
        text: "проверка не проводилась — запустите make validate",
      })
    );
  }
}

function describeScenario() {
  const scenario = state.scenarios.find((s) => s.key === state.scenario);
  $("scenario-desc").textContent = `${scenario.description} Источник: ${scenario.source}`;
}

async function boot() {
  state.meta = await api("/api/meta");
  const scenarios = await api("/api/scenarios");
  state.scenarios = scenarios.scenarios;
  state.scenario = state.scenarios[0].key;

  $("disclaimer").textContent = state.meta.disclaimer;

  const select = $("scenario");
  replace(
    select,
    ...state.scenarios.map((s) => {
      const option = el("option", { text: s.title });
      option.value = s.key;
      return option;
    })
  );
  select.addEventListener("change", () => {
    state.scenario = select.value;
    describeScenario();
    refreshState();
  });

  // Диапазон ползунка: от максимума наблюдений до полутора метров ниже минимума.
  // Всё, что ниже наблюдённого, помечается в интерфейсе как экстраполяция.
  const slider = $("level");
  slider.min = (scenarios.level_observed_min - 1.5).toFixed(2);
  slider.max = scenarios.level_observed_max.toFixed(2);
  slider.value = scenarios.base_level.toFixed(2);
  state.level = parseFloat(slider.value);
  slider.addEventListener("input", onLevelInput);
  slider.addEventListener("change", onLevelCommit);

  $("range-note").textContent =
    `наблюдалось ${scenarios.level_observed_min.toFixed(2)} … ` +
    `${scenarios.level_observed_max.toFixed(2)} м`;

  $("layer-tabs").addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    state.layer = button.dataset.layer;
    for (const node of $("layer-tabs").children) {
      node.classList.toggle("on", node === button);
    }
    renderLegend();
    refreshRaster();
  });

  onLevelInput();
  describeScenario();
  renderLegend();
  initMap(state.meta);
  await refreshState();
  await renderValidation();
}

boot().catch((error) => {
  replace($("probe"), el("span", { cls: "bad", text: error.message }));
  console.error(error);
});
