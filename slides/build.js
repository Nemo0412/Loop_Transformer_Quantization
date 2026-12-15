// Builds slides/loop_quant.pptx. Every chart and table number is read from results/*.json or the CSVs of the earlier runs.
const fs = require("fs"), path = require("path");
const TOOLS = process.env.PPT_TOOLS, SKILL = process.env.PPTX_SKILL;
const pptxgen = require(path.join(TOOLS, "node_modules/pptxgenjs"));
const { applyTheme } = require(path.join(SKILL, "scripts/apply_theme.js"));
const ROOT = path.join(__dirname, "..");
const J = (m, f) => { const p = `${ROOT}/results/${m}/${f}.json`; return fs.existsSync(p) ? JSON.parse(fs.readFileSync(p)) : null; };
const MODELS = [["ouro1.4b", "Ouro-1.4B", 4], ["ouro2.6b", "Ouro-2.6B", 4], ["rllama1.4b", "R-Llama-1.4B", 32], ["huginn3.5b", "Huginn-3.5B", 32], ["loopedmoe8.8b", "LoopedMoE-8.8B", 8]].filter((m) => fs.existsSync(`${ROOT}/results/${m[0]}/exp5_combined.json`));
const SN = MODELS.map((m) => m[1].startsWith("Ouro") ? m[1].replace("-", " ") : m[1].replace(/-[\d.]+B$/, "")); // short names for narrow charts
const NAMES = MODELS.map((m) => m[1]), LN = MODELS.map((m) => `${m[1]} (T=${m[2]})`);
const r3 = (x) => (x === null || x === undefined || Number.isNaN(x) ? null : Math.round(x * 1e4) / 1e4);

const THEME = { name: "LoopQuant", headFontFace: "Calibri", bodyFontFace: "Calibri",
  colors: { dk1: "1A1D2B", lt1: "FFFFFF", dk2: "17233F", lt2: "EEF3FA", accent1: "257DE0", accent2: "F47230", accent3: "00B894",
    accent4: "F2A600", accent5: "8A8F99", accent6: "8FBDF0", hlink: "257DE0", folHlink: "5B6478" } };
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "Quantizing looped transformers";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor, S = pres.ShapeType;
const GRID = "E2E6EC", MUTE = C.folHlink || C.text2;

const num = { x: 12.35, y: 6.98, w: 0.6, h: 0.3, fontSize: 11, color: C.accent5, align: "right" };
const titlePh = { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 0.8, fontSize: 36, bold: true, color: C.text2, align: "left", valign: "middle", margin: 0 };
const ph = (name, type, x, y, w, h, o = {}) => ({ placeholder: { options: Object.assign({ name, type, x, y, w, h, color: C.text1, margin: 0 }, o), text: "" } });
pres.defineSlideMaster({ title: "DARK", background: { color: THEME.colors.dk2 }, objects: [
  ph("title", "title", 0.8, 2.2, 8.2, 1.7, { fontSize: 48, bold: true, color: C.background1, align: "left", valign: "bottom" }),
  ph("body", "body", 0.8, 4.15, 7.6, 1.6, { fontSize: 20, color: C.accent6, align: "left", valign: "top" })] });
pres.defineSlideMaster({ title: "DARK_LIST", background: { color: THEME.colors.dk2 }, objects: [{ placeholder: { options: Object.assign({}, titlePh, { x: 0.8, y: 0.6, w: 11.7, fontSize: 40, color: C.background1 }), text: "" } }] });
pres.defineSlideMaster({ title: "TITLE_ONLY", background: { color: THEME.colors.lt1 }, slideNumber: num, objects: [{ placeholder: { options: titlePh, text: "" } }] });
pres.defineSlideMaster({ title: "CHART_TEXT", background: { color: THEME.colors.lt1 }, slideNumber: num, objects: [
  { placeholder: { options: titlePh, text: "" } }, ph("body", "body", 9.0, 1.7, 3.75, 4.9, { fontSize: 17, valign: "top", align: "left" })] });

let SEC = null;
const section = (t) => { pres.addSection({ title: t }); SEC = t; };
const add = (layout, _section, title, notes) => {
  const s = pres.addSlide({ masterName: layout, sectionTitle: SEC });
  s.addText(title, { placeholder: "title" });
  s.addNotes(notes);
  return s;
};
const T = (s, text, x, y, w, h, o = {}) => s.addText(text, Object.assign({ x, y, w, h, isTextBox: true, margin: 0, fontSize: 16, color: C.text1, valign: "top", align: "left" }, o));
// body: [[bold lead, rest], ...]
const body = (s, rows) => {
  const a = [];
  rows.forEach(([b, t], i) => { a.push({ text: b, options: { bold: true, color: C.accent1, breakLine: true } }); a.push({ text: t, options: { breakLine: i < rows.length - 1, paraSpaceAfter: 14 } }); });
  s.addText(a, { placeholder: "body" });
};
const ax = (o = {}) => Object.assign({ catAxisLabelFontSize: 13, valAxisLabelFontSize: 12, catAxisLabelColor: C.text1, valAxisLabelColor: C.accent5,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", valAxisTitleFontFace: "+mn-lt", catAxisTitleFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  valGridLine: { color: GRID, size: 0.75 }, catGridLine: { style: "none" }, valAxisLineShow: false, dataLabelFontSize: 11, dataLabelColor: C.text1,
  showLegend: true, legendPos: "t", legendFontSize: 13, legendColor: C.text1, showValAxisTitle: true, valAxisTitleFontSize: 12, valAxisTitleColor: C.accent5,
  catAxisTitleFontSize: 12, catAxisTitleColor: C.accent5, showTitle: false }, o);
const bars = (s, data, x, y, w, h, o) => s.addChart(pres.charts.BAR, data, Object.assign({ x, y, w, h, barDir: "col", barGrouping: "clustered", barGapWidthPct: 45, showValue: true, dataLabelPosition: "outEnd" }, ax(o)));
const foot = (s, t) => T(s, t, 0.6, 6.9, 11.4, 0.35, { fontSize: 11, color: C.accent5, valign: "middle" });
const badge = (s, n, x, y, color) => s.addText(String(n), { x, y, w: 0.6, h: 0.6, shape: S.ellipse, fill: { color }, color: C.background1, bold: true, fontSize: 20, align: "center", valign: "middle", margin: 0, objectName: `Badge ${n}` });
const cell = (text, o = {}) => ({ text: String(text), options: Object.assign({ fontSize: 14, color: C.text1, valign: "middle", border: [{ type: "none" }, { type: "none" }, { pt: 0.75, color: GRID }, { type: "none" }] }, o) });
const head = (t, o = {}) => cell(t, Object.assign({ bold: true, color: C.background1, fill: { color: C.text2 } }, o));

const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const NOTES = {};
module.exports = { section, NOTES, mean, SN, pres, C, S, J, MODELS, NAMES, LN, r3, add, T, body, bars, ax, foot, badge, cell, head, THEME, ROOT, GRID, applyTheme, fs, path };
if (require.main === module) { require("./content.js"); }
