const K = require("./build.js");
require("./notes.js")(K.NOTES);
const { pres, C, S, J, MODELS, NAMES, LN, r3, add, T, body, bars, foot, badge, cell, head, ROOT, fs } = K;
const fx = (x, d = 3) => (x === null || x === undefined ? "–" : Number(x).toFixed(d));
const csv = (p) => { const [h, ...r] = fs.readFileSync(`${ROOT}/${p}`, "utf8").trim().split("\n").map((l) => l.trim().match(/("[^"]*"|[^,]*)(,|$)/g).map((v) => v.replace(/,$/, "").replace(/^"|"$/g, ""))); return r.map((v) => Object.fromEntries(h.map((k, i) => [k, v[i]]))); };
const X1 = MODELS.map(([m, , t]) => J(m, `exp1_T${t}`)), X2 = MODELS.map(([m]) => J(m, "exp2_calibration"));
const X3 = MODELS.map(([m]) => J(m, "exp3_schedule_rtn_w4")), X4 = MODELS.map(([m]) => J(m, "exp4_kv")), X5 = MODELS.map(([m]) => J(m, "exp5_combined"));
const G = J("ouro1.4b", "exp5_gsm8k");

// ---------------------------------------------------------------- 1
K.section("Problem");
let s = add("DARK", "Problem", "Quantizing looped transformers", "Course project. A looped transformer runs the same block several times. The question is what that repetition lets us do when we quantize the model, and what it breaks.");
s.addText("What sharing one block across loops changes for low-bit weights and the KV cache", { placeholder: "body" });
s.addShape(S.blockArc, { x: 9.6, y: 2.25, w: 3, h: 3, fill: { color: C.accent1 }, line: { type: "none" }, angleRange: [300, 250], arcThicknessRatio: 0.14, objectName: "Loop ring" });
s.addText("×T", { x: 10.1, y: 3.15, w: 2, h: 1.2, isTextBox: true, fontSize: 54, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });

// ---------------------------------------------------------------- 2
s = add("TITLE_ONLY", "Problem", "One block, run T times", "The block's weights are stored once, so the model file is small. But at run time the weights are read in every loop, and every loop writes its own keys and values. A rounding error in the weights is also applied in every loop. That is why quantization is both attractive and risky here.");
const box = (t, x, y, w, h, fill, color = C.background1) => s.addText(t, { x, y, w, h, shape: S.roundRect, rectRadius: 0.08, fill: { color: fill }, color, fontSize: 18, bold: true, align: "center", valign: "middle", margin: 4, objectName: t });
const arrow = (x, y, w, h = 0, o = {}) => s.addShape(S.line, Object.assign({ x, y, w, h, line: { color: C.accent5, width: 2, endArrowType: "triangle" } }, o));
box("Input", 0.7, 2.4, 1.5, 0.9, C.background2, C.text1); arrow(2.2, 2.85, 0.6);
box("Shared block", 2.85, 2.1, 2.9, 1.5, C.accent1); arrow(5.75, 2.85, 0.6);
box("Output", 6.4, 2.4, 1.5, 0.9, C.background2, C.text1);
s.addShape(S.line, { x: 5.2, y: 3.6, w: 0, h: 0.55, line: { color: C.accent1, width: 2.5 } });
s.addShape(S.line, { x: 3.4, y: 4.15, w: 1.8, h: 0, line: { color: C.accent1, width: 2.5 } });
s.addShape(S.line, { x: 3.4, y: 3.6, w: 0, h: 0.55, line: { color: C.accent1, width: 2.5, beginArrowType: "triangle" } });
T(s, "same weights, T loops", 2.85, 4.25, 2.9, 0.35, { align: "center", color: C.accent1, bold: true });
s.addTable([[head("Model"), head("Params", { align: "right" }), head("Loops T", { align: "right" })],
  ...[["Ouro-1.4B", "1.4 B", 4], ["Ouro-2.6B", "2.6 B", 4], ["R-Llama-1.4B", "1.4 B", 32], ["Huginn", "3.5 B", 32], ["LoopedMoE", "8.8 B", 8]].map((r) => [cell(r[0]), cell(r[1], { align: "right" }), cell(r[2], { align: "right" })])],
  { x: 0.7, y: 4.75, w: 7.2, colW: [3.6, 1.8, 1.8], rowH: 0.34, objectName: "Models" });
[["1×", "Weights are stored once", "but read again in every loop"], ["T×", "The KV cache is stored per loop", "32 loops keep 32 copies of every layer's keys and values"], ["T×", "The rounding error is repeated", "the same weight error enters in every loop"]].forEach(([n, a, b], i) => {
  const y = 1.75 + i * 1.65;
  T(s, n, 8.7, y, 1.2, 0.9, { fontSize: 44, bold: true, color: i === 0 ? C.accent1 : C.accent2, valign: "middle" });
  T(s, [{ text: a, options: { bold: true, breakLine: true } }, { text: b }], 9.95, y, 2.85, 1.2, { fontSize: 16, valign: "middle" });
});

// ---------------------------------------------------------------- 2b the problem
{
  const X2p = MODELS.map(([m]) => J(m, "exp2_calibration")), X5p = MODELS.map(([m]) => J(m, "exp5_combined"));
  const row5 = (i, n) => X5p[i].rows.find((r) => r.config === n);
  const up = (a, b) => r3(100 * (a / b - 1));
  s = add("TITLE_ONLY", "Problem", "The problem: plain low-bit quantization costs a lot", "Before any method, this is what happens if we simply round. Plain 4-bit weights raise perplexity by 4 to 14 percent. 3-bit weights are much worse: Ouro 1.4B goes from 9.7 to 31.5, more than three times. Adding a 3-bit KV cache, quantized loop by loop, raises perplexity by up to 71 percent. On reasoning the damage is larger than perplexity suggests: GSM8K on Ouro 1.4B falls from 80 to 25.5 percent with 4-bit weights and a 3-bit cache. The loop matters in two ways. First, the same weight error is injected again in every loop. The small chart shows the error of the hidden state after the first and after the last loop. In Huginn it accumulates and doubles, from 0.14 to 0.29, and then stops growing. In Ouro 2.6B it grows a little. In R-Llama, Ouro 1.4B and LoopedMoE the later loops absorb it, so it stays flat or shrinks. So more loops do not simply mean more error: each loop adds error and also forgets old error, and what reaches the output comes mostly from the last loops. Second, the cache is stored once per loop, so 32 loops keep 32 copies; it is the part we most want to compress, and the part that breaks most easily.");
  bars(s, [["W4 weights", (i) => up(row5(i, "W4 RTN").ppl, row5(i, "BF16").ppl)], ["W3 weights", (i) => up(X2p[i].eval.rtn_w3.ppl, X2p[i].eval.fp.ppl)], ["W4 + 3-bit cache", (i) => up(row5(i, "W4 RTN + KV3 direct").ppl, row5(i, "BF16").ppl)]]
    .map(([name, f]) => ({ name, labels: K.SN, values: MODELS.map((_, i) => f(i)) })), 0.5, 1.5, 7.6, 5.2,
    { chartColors: [C.accent6, C.accent2, C.text2], valAxisTitle: "perplexity increase over BF16 (%)", valAxisMinVal: 0, dataLabelFormatCode: "0", dataLabelFontSize: 11, legendFontSize: 13 });
  const G3 = MODELS.map(([m]) => J(m, "exp5_gsm8k")), gi = MODELS.map((_, i) => i).filter((i) => G3[i]);
  const gg = (i, n) => `${(100 * G3[i].rows.find((r) => r.config === n).gsm8k).toFixed(1)}%`;
  T(s, "GSM8K, plain rounding", 8.45, 1.5, 4.3, 0.4, { bold: true, fontSize: 18 });
  s.addTable([[head("Model"), head("BF16", { align: "right" }), head("W4", { align: "right" }), head("W4 + 3-bit cache", { align: "right" })],
    ...gi.map((i) => [cell(K.SN[i]), cell(gg(i, "BF16"), { align: "right" }), cell(gg(i, "W4 RTN"), { align: "right" }), cell(gg(i, "W4 RTN + KV3 direct"), { align: "right", bold: true, color: C.accent2 })])],
    { x: 8.45, y: 2.0, w: 4.3, colW: [1.3, 0.85, 0.85, 1.3], rowH: [0.6, 0.45, 0.45, 0.45], objectName: "GSM8K plain" });
  const TR = MODELS.map(([m]) => J(m, "exp6_traj")), te = (i) => TR[i].rows.find((r) => r.config === "W4 plain").err;
  T(s, "State error re-enters every loop (W4 plain)", 8.45, 4.2, 4.3, 0.35, { bold: true, fontSize: 16 });
  bars(s, [["after loop 1", (e) => e[0]], ["after the last loop", (e) => e.at(-1)]].map(([name, f]) => ({ name, labels: K.SN, values: MODELS.map((_, i) => r3(f(te(i)))) })),
    8.3, 4.5, 4.6, 2.35, { chartColors: [C.accent6, C.accent2], valAxisTitle: "state error", showValAxisTitle: false, valAxisMinVal: 0, valAxisMaxVal: 0.5, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", dataLabelFormatCode: "0.00", dataLabelFontSize: 9, catAxisLabelFontSize: 10, legendFontSize: 11, valAxisLabelFontSize: 10 });
  foot(s, "Round-to-nearest, groups of 128; cache: 3 bits per loop, one scale per token and head (3.2–3.4 bits with scales). WikiText-2 test, 200 GSM8K problems.");
}

// ---------------------------------------------------------------- 3
const pc = csv("predict_results/compensation.csv"), ml = csv("predict_results/mlp_compensation.csv"), rc = csv("predict_results/recursive_compensation.csv");
const at4 = (rows, f) => Number(rows.find((r) => r.loop === "4" && f(r)).ppl);
const fp4 = Number(pc.find((r) => r.loop === "4").ppl_bf16);
const fail = [["BF16", fp4], ["W4, no fix", at4(pc, (r) => r.method === "none")], ["W4 + mean error", at4(pc, (r) => r.method === "mean" && r.feedback === "open")],
  ["W4 + recursion", at4(rc, (r) => r.arm === "B zero anchor")], ["W4 + small MLP", at4(ml, (r) => r.arm === "MLP alpha,b")]];
s = add("CHART_TEXT", "Problem", "First attempt: predict the error, subtract it", "This is what I tried first against this problem. The error after loop t+1 depends on the error after loop t, so I fitted predictors and subtracted the predicted error from the state. The best of them explains very little: the cosine between the predicted and true error is about 0.25, and after subtraction about 97 percent of the error is still there. Perplexity hardly moves, and GSM8K does not improve either. The error is mostly input-specific noise. So this project stops repairing the error and instead avoids creating it.");
bars(s, [{ name: "PPL", labels: fail.map((f) => f[0]), values: fail.map((f) => r3(f[1])) }], 0.5, 1.5, 8.1, 5.2, { showLegend: false, chartColors: [K.THEME.colors.accent1], valAxisTitle: "WikiText-2 perplexity (lower is better)", dataLabelFormatCode: "0.00", dataLabelFontSize: 14, valAxisMinVal: 0, valAxisMaxVal: 12 });
body(s, [["Barely predictable", "The predicted and true errors have a cosine of only about 0.25."], ["97% of the error remains", "All three predictors end within 0.02 PPL of plain W4."], ["So we changed the question", "Use the loops to avoid making the error, not to repair it."]]);
foot(s, "Ouro-1.4B, T=4, WikiText-2 test. Earlier runs in predict_results/.");

// ---------------------------------------------------------------- 4
K.section("How we solve it");
s = add("TITLE_ONLY", "Method", "How we solve it: four loop properties, four methods", "This is the whole method on one slide. Each row starts from something that comes from looping the block. The first three techniques are published work. We line them up with the property that makes each one work, run all of them on the same models, and check where each one fails. The fourth row is our own small change. For each one we first show the method and then its effect. At the end we put all four together.");
const rows4 = [["Every loop feeds the same weights\na different input distribution", "Calibrate on all loops", "Fit the 4-bit weights to inputs from every loop, with each loop given equal weight", "GPTQ; trajectory calibration [1]"],
  ["Error from early loops fades;\nerror from the last loops stays", "Spend bits late", "Read 4 bits in early loops and 8 bits in the last few, from one nested weight file", "RAMP [2]"],
  ["States converge, so neighbouring\nloops have similar keys and values", "Store changes, not copies", "Quantize the difference from the previous loop's cache instead of the cache itself", "XQuant-CL [3] across layers;\nLooped Latent Attention [4] across loops"],
  ["Some loops and layers react to an error\nmuch more than others", "Weight the errors, then set the bits", "Measure how far each error moves the output, then spend the cache bits where it matters", "Our change"]];
T(s, "Property of the loop", 1.5, 1.5, 3.8, 0.4, { bold: true, color: C.accent5 });
T(s, "What we do with it", 5.75, 1.5, 4.0, 0.4, { bold: true, color: C.accent5 });
T(s, "Where it comes from", 10.35, 1.5, 2.5, 0.4, { bold: true, color: C.accent5 });
rows4.forEach(([p, h, d, src], i) => {
  const y = 1.95 + i * 1.22;
  s.addShape(S.roundRect, { x: 0.6, y, w: 12.15, h: 1.08, rectRadius: 0.06, fill: { color: C.background2 }, line: { type: "none" }, objectName: `Row ${i + 1}` });
  badge(s, i + 1, 0.75, y + 0.24, i < 3 ? C.accent1 : C.accent2);
  T(s, p, 1.5, y, 4.0, 1.08, { valign: "middle", fontSize: 16 });
  T(s, [{ text: h, options: { bold: true, fontSize: 18, color: C.accent1, breakLine: true } }, { text: d, options: { fontSize: 14 } }], 5.75, y, 4.35, 1.08, { valign: "middle" });
  T(s, src, 10.35, y, 2.3, 1.08, { valign: "middle", fontSize: 14, bold: i === 3 });
});

const MT = require("./method.js")({ K, X4, fx });
const F = {};

F.measure = () => {
s = add("TITLE_ONLY", "Method", "How we measure", "All numbers are simulated quantization: weights and cache values are rounded to the low-bit grid and then computed in BF16. So the results are about accuracy at a given number of bits, not about speed. The main metric is the extra negative log-likelihood over BF16, because it can be compared across models with different perplexities.");
const setup = [["Weights", "3 or 4 bits, asymmetric, groups of 128. Only the looped block is quantized."], ["Calibration", "32 sequences of 512 tokens from the WikiText-2 training split."], ["KV cache", "2 to 4 bits per value, one scale per token and head. Scales are counted in the bit numbers."],
  ["Metrics", "WikiText-2 test perplexity, LAMBADA accuracy, and GSM8K (8-shot) on 200 problems."], ["Main number", "ΔNLL: log-likelihood lost per token versus BF16. 0.01 is about 1% in perplexity."], ["Simulated", "Values are rounded, then computed in BF16. We claim accuracy per bit, not speed."]];
setup.forEach(([h, d], i) => {
  const x = 0.6 + (i % 3) * 4.15, y = 1.65 + Math.floor(i / 3) * 2.55;
  s.addShape(S.roundRect, { x, y, w: 3.85, h: 2.25, rectRadius: 0.06, fill: { color: C.background2 }, line: { type: "none" }, objectName: h });
  T(s, [{ text: h, options: { bold: true, fontSize: 20, color: C.accent1, breakLine: true, paraSpaceAfter: 6 } }, { text: d, options: { fontSize: 16 } }], x + 0.25, y + 0.22, 3.35, 1.85);
});

};
F.dynamics = () => {
s = add("TITLE_ONLY", "What the loops do", "States settle, at very different speeds", "This plot shows how much the hidden state changes from one loop to the next. With 32 loops both models converge: R-Llama is below one percent after loop 7, Huginn needs about 20 loops. The Ouro models stop at 4 loops, when the state is still changing by 21 to 26 percent. LoopedMoE runs 8 loops, and its state also still changes by 18 percent at the end. It does not converge to a fixed point, it uses each loop for a new step. This difference decides later how much the cache can save.");
const line = (data, x, w, o) => s.addChart(pres.charts.LINE, data, K.ax(Object.assign({ x, y: 1.95, w, h: 4.7, lineSize: 2.5, lineDataSymbolSize: 7, valAxisMinVal: 0, valAxisMaxVal: 1.2, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0", showCatAxisTitle: true, catAxisTitle: "loop", valAxisTitle: "change from previous loop (relative)" }, o)));
T(s, "4 or 8 loops: still moving at the end", 0.6, 1.5, 5.6, 0.4, { bold: true, fontSize: 18 });
T(s, "R-Llama and Huginn: 32 loops, converged", 6.9, 1.5, 5.8, 0.4, { bold: true, fontSize: 18 });
const short = [0, 1, 4].filter((i) => MODELS[i]), Tm = Math.max(...short.map((i) => MODELS[i][2]));
line(short.map((i) => ({ name: NAMES[i], labels: Array.from({ length: Tm }, (_, t) => String(t + 1)), values: Array.from({ length: Tm }, (_, t) => r3(X1[i].drift[t])) })), 0.5, 5.8, { chartColors: [C.accent1, C.accent2, C.text2] });
line([2, 3].map((i) => ({ name: NAMES[i], labels: X1[i].loops.map(String), values: X1[i].drift.map(r3) })), 6.8, 6.0, { chartColors: [C.accent3, C.accent4], catAxisLabelFrequency: 5, lineDataSymbolSize: 5, catAxisLabelFontSize: 11 });
foot(s, "Hidden state, 8 × 512 tokens of WikiText-2. Keys and values follow the same trend.");

};
F.early = () => {
s = add("CHART_TEXT", "What the loops do", "Early errors fade, the last one stays", "Here only one loop uses 4-bit weights and all the others are BF16. If that is loop 1, the later loops pull the state back: in R-Llama the error drops from 8.5 percent to 0.2 percent. In the Ouro models only about half is removed, because there are just three loops left. LoopedMoE is interesting: its state never settles, and still 86 percent of the error is gone after 8 loops. So forgetting an error and settling down are two different properties. The first decides whether late bits work, the second whether the cache can stop storing. If the last loop is the quantized one, nothing can repair it and the full error reaches the output.");
bars(s, [["Loop 1 at W4: error right after loop 1", (x) => x.single[0].curve[0]], ["Loop 1 at W4: error at the output", (x) => x.single[0].curve.at(-1)], ["Last loop at W4: error at the output", (x) => x.single.at(-1).curve.at(-1)]]
  .map(([name, f]) => ({ name, labels: LN, values: X1.map((x) => r3(f(x))) })), 0.5, 1.5, 8.2, 5.3, { chartColors: [C.accent6, C.accent1, C.accent2], valAxisTitle: "relative error of the hidden state", dataLabelFormatCode: "0.000", legendPos: "t", legendFontSize: 12, catAxisLabelFontSize: 12 });
body(s, [["T=32: forgotten", "R-Llama keeps 3% of the first loop's error, Huginn 11%."], ["T=4: only half gone", "Ouro has three loops left to recover, which is too few."], ["T=8: forgets without settling", "LoopedMoE keeps 14%, although its state still moves by 18% per loop."], ["Last loop", "Nothing runs after it, so its error stays."]]);
foot(s, "Only one loop uses 4-bit RTN weights; all other loops are BF16. 8 × 512 tokens.");

};
const E2 = (i, k) => (X2[i].eval[k] ? r3(Math.log(X2[i].eval[k].ppl / X2[i].eval.fp.ppl)) : null);
F.e1 = () => {
s = add("TITLE_ONLY", "Results", "Effect 1: calibrate on all loops, not just the first", "GPTQ needs sample inputs to decide how to round. In a looped model the obvious mistake is to collect them from one pass through the block. On Ouro 1.4B, calibrating on loop 1 only is worse than not calibrating at all, for both 4 and 3 bits. Using all loops with equal weight removes between 39 and 68 percent of the 4-bit loss and between 46 and 72 percent of the 3-bit loss. To be fair: on Ouro 2.6B, R-Llama and Huginn, calibrating on the last loop only is already close. So the important thing is to include the later loops. Equal weighting is the choice that was never far from the best.");
T(s, "4-bit weights", 0.6, 1.45, 5, 0.4, { bold: true, fontSize: 18 }); T(s, "3-bit weights", 6.95, 1.45, 5, 0.4, { bold: true, fontSize: 18 });
[4, 3].forEach((b, j) => bars(s, [["No calibration", "rtn"], ["Loop 1 only", "first"], ["Last loop only", "last"], ["All loops, equal weight", "bal"]].map(([name, k]) => ({ name, labels: K.SN, values: X2.map((_, i) => E2(i, `${k}_w${b}`)) })),
  0.5 + j * 6.3, 1.85, 6.1, 4.1, { chartColors: [C.accent5, C.accent4, C.accent2, C.accent1], valAxisTitle: "ΔNLL vs BF16", catAxisLabelFontSize: 11, dataLabelFontSize: 10, dataLabelFormatCode: b === 4 ? "0.00" : "0.0", legendFontSize: 12, valAxisLabelFormatCode: b === 4 ? "0.00" : "0.0" }));
T(s, [{ text: "All loops with equal weight removes 39–68% of the W4 loss and 46–72% of the W3 loss. ", options: { bold: true, color: C.accent1 } }, { text: "Loop 1 alone can be worse than no calibration. The last loop alone comes close on three of the five models." }], 0.6, 6.05, 12.1, 0.75, { fontSize: 17 });
foot(s, "GPTQ, WikiText-2 test. 297 windows for Ouro, 96 for R-Llama, 64 for LoopedMoE, 48 for Huginn (1024 tokens each).");

};

const A = require("./analysis.js")({ K, fx });
const R2 = require("./content2.js")({ K, A, X1, X2, X3, X4, X5, G, E2, fx });
// Order: problem (above) -> how we solve it -> for each method: the method, then its effect -> all together -> wrap-up.
F.measure(); F.dynamics(); F.early();
K.section("Method 1: calibrate on all loops"); MT.gptq(); MT.m1(); F.e1(); A.transfer(); A.parts();
K.section("Method 2: late bits"); MT.m2(); R2.e2(); A.loops();
K.section("Method 3: cache differences"); MT.m3(); R2.e3(); A.cacheWhy();
K.section("Method 4 (ours): weighted bits"); MT.m4(); A.auto(); A.why(); A.grad();
K.section("All together"); R2.combined(); A.traj(); A.drop(); R2.gsm();
require("./closing.js")({ K });
R2.write();
