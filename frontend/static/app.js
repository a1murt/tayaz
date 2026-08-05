/*
 * TAYAZ — клиент.
 *
 * Главный экран — измеренное смещение береговой линии по сегментам побережья.
 * Пролёт ряда берётся ИЗ ОТВЕТА (summary.span_years), а не зашит словом
 * «десятилетие»: окно наблюдений задаётся при сборке слоя и сейчас равно девяти
 * годам. Это единственная величина, которая измеряется честно: в разности
 * двух положений уреза высотный датум сокращается тождественно, поэтому число не
 * зависит от того, в какой системе высот его читают. Восстановленная поверхность
 * осушения и ползунок уровня остались, но убраны во вторичную вкладку: они
 * справочные и внутри наблюдённого диапазона.
 *
 * Никаких внешних тайлов и CDN: MapLibre лежит локально в vendor/, подложки нет
 * принципиально — картой служат сами сегменты и объекты OSM. Демо обязано
 * работать без интернета.
 *
 * Весь DOM собирается через createElement/textContent, без innerHTML: в узлы
 * попадают названия объектов OSM и текстовые поля из ответов API, то есть
 * данные, которые мы не контролируем, и подставлять их как разметку нельзя.
 */

// --- строки интерфейса ------------------------------------------------------
// Один словарь на язык. Казахская и английская версии добавляются сюда же
// ключ в ключ; юридические формулировки переводить нельзя «на глаз», поэтому
// сейчас заполнен только русский.
const STRINGS = {
  ru: {
    brand_native: "Таяз",
    tagline:
      "Измеренное смещение береговой линии по сегментам побережья. " +
      "Казахстанский сектор Каспийского моря, 30 лет спутниковых наблюдений.",

    tab_shift: "Смещение берега",
    tab_reference: "Справочно",

    summary_title: "Сводка по сегментам",
    stat_median: "медиана смещения, м",
    stat_p90: "p90 смещения, м",
    stat_max: "максимум смещения, м",
    stat_significant: "доля значимых сегментов",
    window_prefix: "Окно наблюдений",
    window_segment: "сегмент",
    window_significant: "значимых",
    window_of: "из",
    window_method: "методика",
    summary_absent: "Сводка в ответе не пришла — числа не подставлены.",

    segment_title: "Сегмент",
    segment_hint: "Кликните по сегменту на карте.",
    segment_empty: "Сегмент не выбран.",
    seg_per_span: "за {span} лет",
    seg_ci: "доверительный интервал 95%",
    seg_rate: "темп",
    seg_rate_unit: "м/год",
    seg_years: "лет в ряду",
    seg_window: "годы окна",
    seg_boundary: "пикселей уреза, медиана по годам",
    seg_observed: "смещение, наблюдённое за окно",
    seg_significant_yes: "Значимо: доверительный интервал уже измеренной величины.",
    seg_significant_no:
      "Незначимо: доверительный интервал шире измеренной величины. " +
      "Сегмент не выдаётся как измерение.",
    seg_negative: "Величина отрицательная: урез сместился в сторону суши.",
    seg_foreign:
      "Ближайшая суша принадлежит другой стране, поэтому участок не входит в " +
      "сводные числа: правовая рамка продукта казахстанская.",
    seg_border:
      "Участок у стыка государственных границ: вторая страна почти так же " +
      "близка. Морские границы секторов Каспия заданы соглашениями и в открытых " +
      "наборах отсутствуют, поэтому отнесение здесь приближённое.",
    seg_edge:
      "Сегмент у края расчётной области: берег срезан границей, а расстояние до " +
      "опорной линии завышено. В сводные числа не входит.",
    seg_partial:
      "Собственное окно сегмента короче общего: величина получена умножением " +
      "наклона на полный пролёт ряда, поэтому частично экстраполирована.",

    method_title: "Методика",
    method_fallback:
      "Смещение измерено как разность положений береговой линии между годами. " +
      "В разности высотный датум сокращается, поэтому величина не требует " +
      "пересчёта между шкалой альтиметрии и Балтийской системой высот.",

    legend_title: "Смещение за {span} лет",
    legend_unit: "м",
    legend_classes_note: "классы по медиане и p90 из сводки",
    legend_upto: "до",
    legend_over: "свыше",
    legend_measured: "измеренная величина",
    legend_insignificant:
      "незначимые сегменты: интервал шире величины — не измерение",

    shift_absent_title: "Слой смещения не собран.",
    shift_absent_how: "python pipeline/06_shift.py",
    shift_failed: "Слой смещения недоступен.",
    shift_empty: "В слое нет сегментов.",

    ref_warning:
      "Справочный раздел. Показана восстановленная поверхность осушения внутри " +
      "наблюдённого диапазона уровня: отметка, при которой пиксель вышел из-под " +
      "воды. Это не батиметрия и не навигационное пособие. Основанием для " +
      "проектных решений служит только измеренное смещение берега.",
    ref_unavailable: "Справочные слои недоступны: модель не загружена.",

    scenario_label: "Сценарий падения уровня",
    level_label: "Уровень моря",
    level_observed: "наблюдалось",
    year_out_none: "год вне сценария",
    year_out_prefix: "≈",
    year_out_suffix: "год",
    source_prefix: "Источник:",
    source_status_prefix: "Статус источника:",

    stat_water: "площадь воды, км²",
    stat_land_gain: "суши прибавилось, км²",
    stat_land_loss: "воды было больше, км²",
    stat_islands: "островов осталось",
    stat_islands_area: "их площадь, км²",

    ref_layer_label: "Слой",
    layer_surface: "Вода / суша",
    layer_relief: "Поверхность осушения",
    layer_uncertainty: "Погрешность",
    hint_surface:
      "Синее — вода при выбранном уровне. Охра — участки, осушенные относительно " +
      "последнего наблюдённого года.",
    hint_relief:
      "Восстановленная отметка, при которой каждый пиксель вышел из-под воды. " +
      "Светлое — высокая отметка, тёмное — низкая. Ровный тёмный тон означает " +
      "«ниже наблюдённого диапазона уровня»: про эти пиксели известно только это.",
    hint_uncertainty:
      "Полуширина полосы, внутри которой данные не различают положение отметки. " +
      "Красное — там, где модели верить нельзя.",
    legend_surface_water: "вода при выбранном уровне",
    legend_surface_dry: "осушится относительно последнего наблюдённого года",
    legend_relief_high: "высокая отметка",
    legend_relief_low: "низкая отметка",
    legend_relief_below: "ниже наблюдённого диапазона уровня",
    legend_unc_low: "узкая полоса — отметка определена уверенно",
    legend_unc_high: "широкая полоса — данные не различают отметку",

    probe_title: "Точка",
    probe_hint: "Кликните по карте, чтобы узнать, что модель знает о точке.",
    probe_level: "отметка осушения",
    probe_scale: "шкала DAHITI, не Балтийская система высот",
    probe_years: "лет наблюдений",
    probe_errors: "несогласованных",
    probe_submerged: "при выбранном уровне — под водой",
    probe_dry: "при выбранном уровне — суша",

    validation_title: "Проверка модели",
    validation_absent: "проверка не проводилась — запустите make validate",
    validation_holdout_years: "лет исключены из обучения:",
    validation_displacement: "смещение",
    validation_agreement: "совпадение",
    validation_mean: "среднее смещение уреза",
    validation_pixel: "при пикселе",
    validation_jrc: "согласие с JRC GSW:",
    validation_etopo: "корреляция с ETOPO1:",
    validation_spearman: "(Спирмен)",

    loading: "считаю…",
    unit_m: "м",
    unit_km: "км",
    dash: "—",

    sources:
      "Landsat C2 L2 (USGS) · DAHITI (Schwatke et al., 2015) · " +
      "JRC Global Surface Water · OpenStreetMap (ODbL)",
  },
};

const LANG = "ru";
const t = (key) => STRINGS[LANG][key];

/**
 * Подставляет пролёт ряда в подпись величины.
 *
 * Пролёт — это разность крайних годов окна, и он приходит в сводке слоя. Раньше
 * подписи говорили «за десятилетие», хотя окно охватывает девять лет: подпись
 * округляла величину, которую сама же и называет. Если сводки нет, подставлять
 * нечего — тогда остаётся нейтральная формулировка без числа, а не выдуманное
 * «10».
 */
function spanLabel(template) {
  const span = Number(state?.shift?.summary?.span_years);
  if (!Number.isFinite(span) || span <= 0) {
    return template.replace(" за {span} лет", "").replace("за {span} лет", "за окно наблюдений");
  }
  return template.replace("{span}", String(span));
}

// --- цвета шкалы ------------------------------------------------------------
// Совпадают с переменными в style.css: легенда в панели и слой на карте должны
// быть одним и тем же, иначе легенда врёт.
const SHIFT_COLORS = ["#f2d06b", "#e08a3c", "#c0432c"];
const INSIGNIFICANT_COLOR = "#7d918f";

const REF_LEGENDS = {
  surface: [
    ["#1c4e7a", "legend_surface_water"],
    ["#c48d4a", "legend_surface_dry"],
  ],
  relief: [
    ["#e6c07a", "legend_relief_high"],
    ["#28466b", "legend_relief_low"],
    ["#0c2242", "legend_relief_below"],
  ],
  uncertainty: [
    ["#3ce650", "legend_unc_low"],
    ["#ff5050", "legend_unc_high"],
  ],
};

const REF_HINTS = {
  surface: "hint_surface",
  relief: "hint_relief",
  uncertainty: "hint_uncertainty",
};

// Имя растрового эндпоинта не совпадает с подписью слоя: подпись переписана,
// чтобы не называть восстановленную поверхность батиметрией, а API менять нельзя.
const REF_RASTER_PATH = {
  surface: null, // строится с уровнем, см. rasterUrl()
  relief: "/api/bathymetry.png",
  uncertainty: "/api/uncertainty.png",
};

const $ = (id) => document.getElementById(id);

const state = {
  mode: "shift",
  shift: null, // { features, summary, breaks }
  meta: null,
  scenarios: [],
  scenario: null,
  level: null,
  refLayer: "surface",
  refReady: false,
  selected: -1,
};

let map = null;
let busy = 0;

// --- помощники сборки DOM ---------------------------------------------------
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

function statTile(value, label) {
  return el("div", { cls: "stat" }, [
    el("b", { text: value }),
    el("span", { text: label }),
  ]);
}

function setBusy(on) {
  busy += on ? 1 : -1;
  $("loading").classList.toggle("hidden", busy <= 0);
}

function fmt(value, digits = 0) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) {
    return t("dash");
  }
  return Number(value).toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

// Мягкий запрос: 404 и сетевые сбои — не исключение, а состояние интерфейса.
// Слой смещения собирается отдельным шагом конвейера и может отсутствовать.
async function tryApi(path) {
  try {
    const response = await fetch(path);
    if (!response.ok) return { ok: false, status: response.status };
    return { ok: true, data: await response.json() };
  } catch (error) {
    return { ok: false, status: 0, error };
  }
}

async function api(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} → ${response.status}`);
  return response.json();
}

// --- слой смещения ----------------------------------------------------------
function bboxOf(features) {
  let west = Infinity;
  let south = Infinity;
  let east = -Infinity;
  let north = -Infinity;

  const visit = (coords) => {
    if (typeof coords[0] === "number") {
      const [lon, lat] = coords;
      if (!Number.isFinite(lon) || !Number.isFinite(lat)) return;
      west = Math.min(west, lon);
      east = Math.max(east, lon);
      south = Math.min(south, lat);
      north = Math.max(north, lat);
      return;
    }
    for (const part of coords) visit(part);
  };

  for (const feature of features) {
    if (feature.geometry && feature.geometry.coordinates) visit(feature.geometry.coordinates);
  }
  return Number.isFinite(west) ? [west, south, east, north] : null;
}

/**
 * Разбор ответа /api/shift. Допускаем и «голый» FeatureCollection со сводкой в
 * корне (как его пишет 06_shift.py), и обёртку {summary, features}. Числа сводки
 * берём только из ответа: пересчитывать их на клиенте — значит выдумывать.
 */
function parseShift(payload) {
  const features = Array.isArray(payload.features) ? payload.features : [];
  const summary = payload.summary && typeof payload.summary === "object" ? payload.summary : null;

  // Служебные поля для выражений MapLibre: модуль величины (шкала строится по
  // модулю, знак показывается в карточке) и индекс для подсветки выбранного.
  features.forEach((feature, index) => {
    const props = feature.properties || (feature.properties = {});
    const shift = Number(props.shift_m);
    props._mag = Number.isFinite(shift) ? Math.abs(shift) : 0;
    props._i = index;
  });

  const median = summary ? Number(summary.shift_median_m) : NaN;
  const p90 = summary ? Number(summary.shift_p90_m) : NaN;
  const breaks =
    Number.isFinite(median) && Number.isFinite(p90) && p90 > median && median > 0
      ? [median, p90]
      : null;

  return { features, summary, breaks };
}

function shiftColorExpression(breaks) {
  if (!breaks) return SHIFT_COLORS[1];
  return ["step", ["get", "_mag"], SHIFT_COLORS[0], breaks[0], SHIFT_COLORS[1], breaks[1], SHIFT_COLORS[2]];
}

function addShiftLayers() {
  const { features, breaks } = state.shift;
  const color = shiftColorExpression(breaks);
  const radius = ["interpolate", ["linear"], ["zoom"], 5, 3.5, 9, 6, 13, 11];

  map.addSource("shift", {
    type: "geojson",
    data: { type: "FeatureCollection", features },
  });

  // Незначимые сегменты рисуются полупрозрачным контуром без заливки и
  // пунктиром там, где сегмент задан линией. Требование: их нельзя спутать с
  // измерением ни на карте, ни в легенде.
  map.addLayer({
    id: "shift-line-insignificant",
    type: "line",
    source: "shift",
    filter: ["!", ["to-boolean", ["get", "significant"]]],
    paint: {
      "line-color": INSIGNIFICANT_COLOR,
      "line-width": 2,
      "line-opacity": 0.5,
      "line-dasharray": [2, 2],
    },
  });
  map.addLayer({
    id: "shift-line",
    type: "line",
    source: "shift",
    filter: ["to-boolean", ["get", "significant"]],
    paint: { "line-color": color, "line-width": 4, "line-opacity": 0.95 },
  });
  map.addLayer({
    id: "shift-point-insignificant",
    type: "circle",
    source: "shift",
    filter: ["!", ["to-boolean", ["get", "significant"]]],
    paint: {
      "circle-radius": radius,
      "circle-color": INSIGNIFICANT_COLOR,
      "circle-opacity": 0.12,
      "circle-stroke-width": 1,
      "circle-stroke-color": INSIGNIFICANT_COLOR,
      "circle-stroke-opacity": 0.55,
    },
  });
  map.addLayer({
    id: "shift-point",
    type: "circle",
    source: "shift",
    filter: ["to-boolean", ["get", "significant"]],
    paint: {
      "circle-radius": radius,
      "circle-color": color,
      "circle-opacity": 0.92,
      "circle-stroke-width": 1,
      "circle-stroke-color": "#0d1618",
    },
  });
  map.addLayer({
    id: "shift-selected",
    type: "circle",
    source: "shift",
    filter: ["==", ["get", "_i"], -1],
    paint: {
      "circle-radius": ["interpolate", ["linear"], ["zoom"], 5, 7, 9, 10, 13, 16],
      "circle-color": "rgba(0,0,0,0)",
      "circle-stroke-width": 2,
      "circle-stroke-color": "#4fb3a6",
    },
  });

  const hit = ["shift-point", "shift-point-insignificant", "shift-line", "shift-line-insignificant"];
  map.on("mousemove", (event) => {
    if (state.mode !== "shift") return;
    const found = map.queryRenderedFeatures(event.point, { layers: hit });
    map.getCanvas().style.cursor = found.length ? "pointer" : "";
  });
}

function selectSegment(index) {
  state.selected = index;
  if (map && map.getLayer("shift-selected")) {
    map.setFilter("shift-selected", ["==", ["get", "_i"], index]);
  }
}

function renderShiftSummary() {
  const summary = state.shift ? state.shift.summary : null;
  const stats = $("shift-stats");
  const windowNote = $("shift-window");

  if (!summary) {
    replace(stats);
    windowNote.textContent = t("summary_absent");
    $("method-note").textContent = t("method_fallback");
    return;
  }

  const total = Number(summary.segments_total);
  const significant = Number(summary.segments_significant);
  const share =
    Number.isFinite(total) && total > 0 && Number.isFinite(significant)
      ? `${fmt((100 * significant) / total, 0)} %`
      : t("dash");

  replace(
    stats,
    statTile(fmt(summary.shift_median_m), t("stat_median")),
    statTile(fmt(summary.shift_p90_m), t("stat_p90")),
    statTile(fmt(summary.shift_max_m), t("stat_max")),
    statTile(share, t("stat_significant"))
  );

  const parts = [];
  const years = Array.isArray(summary.window_years) ? summary.window_years : null;
  if (years && years.length >= 2) {
    parts.push(`${t("window_prefix")}: ${years[0]}–${years[years.length - 1]}`);
  }
  if (Number.isFinite(Number(summary.segment_km))) {
    parts.push(`${t("window_segment")} ${fmt(summary.segment_km, 1)} ${t("unit_km")}`);
  }
  if (Number.isFinite(total) && Number.isFinite(significant)) {
    parts.push(`${t("window_significant")} ${fmt(significant)} ${t("window_of")} ${fmt(total)}`);
  }
  if (summary.method_version) {
    parts.push(`${t("window_method")} ${String(summary.method_version)}`);
  }
  windowNote.textContent = parts.join(" · ");

  $("method-note").textContent = summary.note ? String(summary.note) : t("method_fallback");
}

function renderSegmentCard(props) {
  const card = $("segment-card");

  if (!props) {
    card.className = "card empty";
    replace(card, el("span", { text: t("segment_empty") }));
    return;
  }

  card.className = "card";
  const shift = Number(props.shift_m);
  const significant = props.significant === true || props.significant === "true";

  const rows = el("dl");
  const addRow = (label, value) => {
    rows.append(el("dt", { text: label }), el("dd", { text: value }));
  };

  addRow(
    t("seg_ci"),
    Number.isFinite(Number(props.shift_ci95_m))
      ? `± ${fmt(props.shift_ci95_m)} ${t("unit_m")}`
      : t("dash")
  );
  addRow(t("seg_rate"), `${fmt(props.rate_m_per_year, 2)} ${t("seg_rate_unit")}`);
  addRow(t("seg_years"), fmt(props.years));
  if (props.year_from && props.year_to) {
    addRow(t("seg_window"), `${props.year_from}–${props.year_to}`);
  }
  // Не «длина берега»: прежний оценщик считал её числом переходов между
  // пикселями и скакал между годами в 2,5 раза на изрезанном берегу. Здесь
  // показано то, на чём фактически держится оценка сегмента, — сколько
  // пикселей уреза в него попало.
  if (Number.isFinite(Number(props.boundary_px_median))) {
    addRow(t("seg_boundary"), fmt(props.boundary_px_median));
  }
  if (Number.isFinite(Number(props.observed_total_m))) {
    addRow(t("seg_observed"), `${fmt(props.observed_total_m)} ${t("unit_m")}`);
  }

  const nodes = [
    el("div", { cls: "headline" }, [
      document.createTextNode(`${fmt(shift)} ${t("unit_m")}`),
      el("small", { text: spanLabel(t("seg_per_span")) }),
    ]),
    rows,
    el("div", {
      cls: significant ? "flag ok" : "flag",
      text: significant ? t("seg_significant_yes") : t("seg_significant_no"),
    }),
  ];
  if (Number.isFinite(shift) && shift < 0) {
    nodes.push(el("div", { cls: "flag", text: t("seg_negative") }));
  }

  // Смещение считается как наклон, умноженный на ОБЩИЙ пролёт окна, — иначе
  // сегменты нельзя было бы сравнивать между собой. Но если сегмент наблюдался
  // не все эти годы, часть величины получена продлением наклона за пределы
  // собственных наблюдений, и об этом обязано быть сказано в карточке, а не
  // только в методике.
  if (props.in_kazakhstan === false || props.in_kazakhstan === "false") {
    nodes.push(el("div", { cls: "flag", text: t("seg_foreign") }));
  }
  if (props.country_confident === false || props.country_confident === "false") {
    nodes.push(el("div", { cls: "flag", text: t("seg_border") }));
  }

  if (props.at_grid_edge === true || props.at_grid_edge === "true") {
    nodes.push(el("div", { cls: "flag", text: t("seg_edge") }));
  }

  const own = Number(props.year_to) - Number(props.year_from);
  const span = Number(props.span_years);
  if (Number.isFinite(own) && Number.isFinite(span) && own < span) {
    nodes.push(el("div", { cls: "flag", text: t("seg_partial") }));
  }

  replace(card, ...nodes);
}

function renderShiftLegend() {
  const legend = $("legend");
  const breaks = state.shift ? state.shift.breaks : null;

  const nodes = [
    el("div", {
      cls: "legend-title",
      text: `${spanLabel(t("legend_title"))}, ${t("legend_unit")}`,
    }),
  ];

  if (breaks) {
    const labels = [
      `${t("legend_upto")} ${fmt(breaks[0])}`,
      `${fmt(breaks[0])} … ${fmt(breaks[1])}`,
      `${t("legend_over")} ${fmt(breaks[1])}`,
    ];
    labels.forEach((label, index) => {
      nodes.push(
        el("div", {}, [
          el("i", { style: { background: SHIFT_COLORS[index] } }),
          document.createTextNode(label),
        ])
      );
    });
    nodes.push(el("div", { cls: "legend-aside", text: t("legend_classes_note") }));
  } else {
    nodes.push(
      el("div", {}, [
        el("i", { style: { background: SHIFT_COLORS[1] } }),
        document.createTextNode(t("legend_measured")),
      ])
    );
  }

  // Незначимые сегменты вынесены за черту и не подписаны величиной: они не
  // измерение и не должны читаться как ещё один класс шкалы.
  nodes.push(
    el("div", { cls: "legend-aside" }, [
      el("i", { cls: "insig" }),
      document.createTextNode(t("legend_insignificant")),
    ])
  );

  replace(legend, ...nodes);
  legend.classList.remove("hidden");
}

function renderRefLegend() {
  const rows = REF_LEGENDS[state.refLayer].map(([color, key]) =>
    el("div", {}, [
      el("i", { style: { background: color } }),
      document.createTextNode(t(key)),
    ])
  );
  replace($("legend"), ...rows);
  $("legend").classList.remove("hidden");
  $("layer-hint").textContent = t(REF_HINTS[state.refLayer]);
}

// --- справочные растры ------------------------------------------------------
function rasterUrl() {
  if (state.refLayer === "surface") {
    return `/api/surface.png?level=${state.level.toFixed(3)}`;
  }
  return REF_RASTER_PATH[state.refLayer];
}

function refreshRaster() {
  const source = map && map.getSource("reference");
  if (source) source.updateImage({ url: rasterUrl() });
}

async function refreshRefState() {
  if (!state.refReady) return;
  setBusy(true);
  try {
    const info = await api(
      `/api/state?level=${state.level.toFixed(3)}&scenario=${encodeURIComponent(state.scenario)}`
    );
    const change = info.area_change_km2;
    replace(
      $("ref-stats"),
      statTile(fmt(info.water_area_km2), t("stat_water")),
      statTile(fmt(Math.abs(change)), change >= 0 ? t("stat_land_gain") : t("stat_land_loss")),
      statTile(fmt(info.islands_count), t("stat_islands")),
      statTile(fmt(info.islands_area_km2, 1), t("stat_islands_area"))
    );
    $("year-out").textContent = info.year
      ? `${t("year_out_prefix")} ${info.year} ${t("year_out_suffix")}`
      : t("year_out_none");

    const warn = $("extrap");
    warn.classList.toggle("hidden", !info.extrapolation);
    warn.textContent = info.extrapolation_note || "";
  } finally {
    setBusy(false);
  }
}

async function onMapClickProbe(event) {
  const { lng, lat } = event.lngLat;
  const box = $("probe");
  const result = await tryApi(`/api/probe?lon=${lng.toFixed(5)}&lat=${lat.toFixed(5)}`);
  if (!result.ok) {
    replace(box, el("span", { cls: "bad", text: `/api/probe → ${result.status}` }));
    return;
  }

  const probe = result.data;
  if (probe.status !== "resolved") {
    replace(box, el("span", { cls: "bad", text: probe.note || probe.status }));
    return;
  }

  const submerged = state.level > probe.drying_level_m;
  replace(
    box,
    el("b", {
      text: `${t("probe_level")} ${probe.drying_level_m.toFixed(2)} ${t("unit_m")}`,
    }),
    document.createTextNode(` ± ${probe.uncertainty_m.toFixed(2)}`),
    el("br"),
    // Шкала называется прямо у числа, а не в оговорке внизу панели. Без неё
    // «−27,43 м» визуально неотличимо от отметки в Балтийской системе, которой
    // оперирует закон, — а датумы разные, и складывать их нельзя.
    el("small", { cls: "muted", text: t("probe_scale") }),
    el("br"),
    document.createTextNode(
      `${t("probe_years")}: ${probe.n_valid_years}, ${t("probe_errors")}: ${probe.fit_errors}`
    ),
    el("br"),
    el("span", {
      cls: submerged ? "ok" : "bad",
      text: submerged ? t("probe_submerged") : t("probe_dry"),
    })
  );
}

async function renderValidation() {
  const box = $("validation");
  const result = await tryApi("/api/validation");
  if (!result.ok) {
    replace(box, el("span", { cls: "bad", text: t("validation_absent") }));
    return;
  }

  const report = result.data;
  const holdout = report.holdout;
  const nodes = [
    document.createTextNode(
      `${holdout.holdout_years.length} ${t("validation_holdout_years")}`
    ),
    el("br"),
  ];

  for (const row of holdout.per_year) {
    nodes.push(document.createTextNode(`${row.year}: ${t("validation_displacement")} `));
    nodes.push(
      el("b", { text: `${fmt(row.mean_shoreline_displacement_m)} ${t("unit_m")}` })
    );
    nodes.push(
      document.createTextNode(
        `, ${t("validation_agreement")} ${(100 * row.pixel_agreement).toFixed(1)}%`
      )
    );
    nodes.push(el("br"));
  }

  nodes.push(
    el("b", {
      text: `${t("validation_mean")} ${fmt(holdout.mean_displacement_m)} ${t("unit_m")}`,
    })
  );
  nodes.push(
    document.createTextNode(` ${t("validation_pixel")} ${holdout.pixel_size_m} ${t("unit_m")}`)
  );

  const jrc = report.jrc_cross_check;
  if (jrc && jrc.mean_agreement) {
    nodes.push(el("br"));
    nodes.push(document.createTextNode(`${t("validation_jrc")} `));
    nodes.push(el("b", { text: `${(100 * jrc.mean_agreement).toFixed(1)}%` }));
  }

  const etopo = report.etopo_comparison;
  if (etopo && etopo.status === "ok") {
    nodes.push(el("br"));
    nodes.push(document.createTextNode(`${t("validation_etopo")} `));
    nodes.push(el("b", { text: etopo.spearman.toFixed(2) }));
    nodes.push(document.createTextNode(` ${t("validation_spearman")}`));
  }

  replace(box, ...nodes);
}

// --- режимы -----------------------------------------------------------------
const SHIFT_LAYERS = [
  "shift-line-insignificant",
  "shift-line",
  "shift-point-insignificant",
  "shift-point",
  "shift-selected",
];

function setVisibility(ids, visible) {
  if (!map) return;
  for (const id of ids) {
    if (map.getLayer(id)) {
      map.setLayoutProperty(id, "visibility", visible ? "visible" : "none");
    }
  }
}

function applyMode() {
  const isShift = state.mode === "shift";
  $("view-shift").classList.toggle("hidden", !isShift);
  $("view-reference").classList.toggle("hidden", isShift);

  setVisibility(SHIFT_LAYERS, isShift);
  setVisibility(["reference-raster"], !isShift);

  if (isShift) {
    if (state.shift) renderShiftLegend();
    else $("legend").classList.add("hidden");
  } else if (state.refReady) {
    renderRefLegend();
  } else {
    $("legend").classList.add("hidden");
  }
}

// --- карта ------------------------------------------------------------------
async function initMap(bounds) {
  map = new maplibregl.Map({
    container: "map",
    style: {
      version: 8,
      sources: {},
      layers: [{ id: "bg", type: "background", paint: { "background-color": "#0a1214" } }],
    },
    bounds,
    fitBoundsOptions: { padding: 28 },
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

  await new Promise((resolve) => map.on("load", resolve));

  // Справочный растр кладём первым, чтобы сегменты смещения всегда были поверх.
  if (state.meta && state.meta.aoi_wgs84 && state.level !== null) {
    const b = state.meta.aoi_wgs84;
    map.addSource("reference", {
      type: "image",
      url: rasterUrl(),
      coordinates: [
        [b.lon_min, b.lat_max],
        [b.lon_max, b.lat_max],
        [b.lon_max, b.lat_min],
        [b.lon_min, b.lat_min],
      ],
    });
    map.addLayer({
      id: "reference-raster",
      type: "raster",
      source: "reference",
      layout: { visibility: "none" },
      paint: { "raster-opacity": 1 },
    });
  }

  if (state.shift && state.shift.features.length) addShiftLayers();

  // Объекты OSM — единственная географическая привязка: подложки нет.
  const assets = await tryApi("/api/assets");
  if (assets.ok && assets.data && Array.isArray(assets.data.features)) {
    map.addSource("assets", { type: "geojson", data: assets.data });
    map.addLayer({
      id: "assets-dot",
      type: "circle",
      source: "assets",
      paint: {
        "circle-radius": 3,
        "circle-color": "#e9d8a6",
        "circle-stroke-width": 1,
        "circle-stroke-color": "#0d1618",
      },
    });

    // Подписи — обычным DOM, а не слоем symbol: text-field требует в стиле
    // ссылку на glyphs, то есть шрифтовый сервер. Его нет и не будет — работа
    // без интернета обязательна, — и слой symbol молча ронял бы ошибку в консоль.
    for (const feature of assets.data.features) {
      const name = feature.properties && feature.properties.name;
      const coords = feature.geometry && feature.geometry.coordinates;
      if (!name || !Array.isArray(coords) || feature.geometry.type !== "Point") continue;
      new maplibregl.Marker({
        element: el("div", { cls: "asset-label", text: String(name) }),
        anchor: "top",
        offset: [0, 5],
      })
        .setLngLat([coords[0], coords[1]])
        .addTo(map);
    }
  }

  // Слои появились позже панели — приводим их видимость к текущему режиму.
  applyMode();

  map.on("click", (event) => {
    if (state.mode === "shift") {
      const hits = map.queryRenderedFeatures(event.point, {
        layers: SHIFT_LAYERS.filter((id) => id !== "shift-selected" && map.getLayer(id)),
      });
      if (!hits.length) return;
      const props = hits[0].properties;
      selectSegment(Number(props._i));
      renderSegmentCard(props);
    } else if (state.refReady) {
      onMapClickProbe(event);
    }
  });
}

// --- запуск -----------------------------------------------------------------
function applyStaticStrings() {
  for (const node of document.querySelectorAll("[data-t]")) {
    node.textContent = t(node.dataset.t);
  }
  document.documentElement.lang = LANG;
}

/** Слой смещения собирается отдельным шагом конвейера, поэтому его отсутствие —
 *  штатное состояние интерфейса, а не ошибка. Показываем, чего именно нет. */
function showShiftProblem(status) {
  const box = $("shift-status");
  box.classList.remove("hidden");
  if (status === 404) {
    replace(
      box,
      el("div", { text: t("shift_absent_title") }),
      el("code", { text: t("shift_absent_how") })
    );
  } else if (status === "empty") {
    replace(box, el("div", { text: t("shift_empty") }));
  } else {
    replace(
      box,
      el("div", { text: t("shift_failed") }),
      el("code", { text: `/api/shift → ${status || "нет ответа"}` })
    );
  }
  $("summary-block").classList.add("hidden");
}

async function setupReference(scenarios) {
  state.scenarios = scenarios.scenarios || [];
  if (!state.scenarios.length) throw new Error("сценарии не заданы");
  state.scenario = state.scenarios[0].key;

  const select = $("scenario");
  replace(
    select,
    ...state.scenarios.map((s) => {
      const option = el("option", { text: s.title });
      option.value = s.key;
      return option;
    })
  );
  const describe = () => {
    const scenario = state.scenarios.find((s) => s.key === state.scenario);
    // Статус источника печатается рядом с самим источником. Два из трёх
    // сценариев — чужие прогнозы, реквизиты которых не сверены; подавать их
    // наравне с собственным расчётом значило бы выдавать пересказ за факт.
    const parts = scenario
      ? [scenario.description, `${t("source_prefix")} ${scenario.source}`]
      : [];
    if (scenario && scenario.source_status) {
      parts.push(`${t("source_status_prefix")} ${scenario.source_status}`);
    }
    $("scenario-desc").textContent = parts.join(" ");
  };
  select.addEventListener("change", () => {
    state.scenario = select.value;
    describe();
    refreshRefState();
  });
  describe();

  // Диапазон ползунка: от максимума наблюдений до полутора метров ниже минимума.
  // Всё, что ниже наблюдённого, помечается в интерфейсе как экстраполяция.
  const slider = $("level");
  slider.min = (scenarios.level_observed_min - 1.5).toFixed(2);
  slider.max = scenarios.level_observed_max.toFixed(2);
  slider.value = scenarios.base_level.toFixed(2);
  state.level = parseFloat(slider.value);
  $("level-out").textContent = `${state.level.toFixed(2)} ${t("unit_m")}`;

  slider.addEventListener("input", () => {
    state.level = parseFloat(slider.value);
    $("level-out").textContent = `${state.level.toFixed(2)} ${t("unit_m")}`;
  });
  slider.addEventListener("change", () => {
    if (state.refLayer === "surface") refreshRaster();
    refreshRefState();
  });

  $("range-note").textContent =
    `${t("level_observed")} ${scenarios.level_observed_min.toFixed(2)} … ` +
    `${scenarios.level_observed_max.toFixed(2)} ${t("unit_m")}`;

  $("layer-tabs").addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    state.refLayer = button.dataset.layer;
    for (const node of $("layer-tabs").children) {
      node.classList.toggle("on", node === button);
    }
    renderRefLegend();
    refreshRaster();
  });
}

async function boot() {
  applyStaticStrings();
  renderSegmentCard(null);

  setBusy(true);
  const [shiftResult, metaResult] = await Promise.all([
    tryApi("/api/shift"),
    tryApi("/api/meta"),
  ]);
  setBusy(false);

  if (shiftResult.ok) {
    const parsed = parseShift(shiftResult.data);
    if (parsed.features.length) {
      state.shift = parsed;
      renderShiftSummary();
    } else {
      showShiftProblem("empty");
    }
  } else {
    showShiftProblem(shiftResult.status);
  }

  if (metaResult.ok) state.meta = metaResult.data;

  // Справочный раздел живёт на модели дна; главный экран от неё не зависит.
  const scenariosResult = metaResult.ok ? await tryApi("/api/scenarios") : { ok: false };
  if (scenariosResult.ok) {
    try {
      await setupReference(scenariosResult.data);
      state.refReady = true;
    } catch (error) {
      console.error(error);
    }
  }
  if (!state.refReady) {
    $("ref-body").classList.add("hidden");
    const box = $("ref-unavailable");
    box.classList.remove("hidden");
    box.textContent = t("ref_unavailable");
  }

  const bounds =
    (state.shift && bboxOf(state.shift.features)) ||
    (state.meta && state.meta.aoi_wgs84
      ? [
          state.meta.aoi_wgs84.lon_min,
          state.meta.aoi_wgs84.lat_min,
          state.meta.aoi_wgs84.lon_max,
          state.meta.aoi_wgs84.lat_max,
        ]
      : null);

  // Карту поднимаем, но не ждём: событие load приходит только после первого
  // кадра WebGL, а его может не быть (фоновая вкладка, программный рендер).
  // Панель с числами обязана заполниться в любом случае.
  if (bounds) {
    initMap([
      [bounds[0], bounds[1]],
      [bounds[2], bounds[3]],
    ]).catch((error) => console.error(error));
  }

  $("mode-tabs").addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    state.mode = button.dataset.mode;
    for (const node of $("mode-tabs").children) {
      node.classList.toggle("on", node === button);
    }
    applyMode();
  });

  applyMode();

  if (state.refReady) {
    await refreshRefState();
    await renderValidation();
  }
}

boot().catch((error) => {
  const box = $("shift-status");
  box.classList.remove("hidden");
  replace(box, el("div", { text: String(error && error.message ? error.message : error) }));
  console.error(error);
});
