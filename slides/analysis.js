// Intermediate results that explain the method. Each function adds one slide; content.js and content2.js call them in order.
module.exports = ({ K, fx }) => {
  const { pres, C, S, J, MODELS, LN, NAMES, THEME, r3, add, T, body, bars, ax, foot, cell, head } = K;
  const R = { align: "right" }, M = { align: "center" };
  const X = (f) => MODELS.map(([m]) => J(m, f));
  const med = (a) => { const b = [...a].sort((x, y) => x - y), n = b.length; return n % 2 ? b[(n - 1) / 2] : (b[n / 2 - 1] + b[n / 2]) / 2; };
  const shade = (v) => (v > 1.7 ? "2F6FBF" : v > 1.4 ? "7FB0E8" : v > 1.15 ? "BBD5F4" : v > 1.03 ? "E3EEFB" : "FFFFFF");
  const lines = (s, data, x, y, w, h, o) => s.addChart(pres.charts.LINE, data, ax(Object.assign({ x, y, w, h, lineSize: 2.5, lineDataSymbolSize: 7 }, o)));
  const sg = (v, d = 3) => { const t = v.toFixed(d); return Number(t) === 0 ? (0).toFixed(d) : t.replace("-", "−"); };
  const hl = (a) => a.map((r) => ({ text: r.text, options: r.options ? { bold: true, color: C.accent1 } : {} }));
  const A = {};

  // why one set of weights is enough
  A.transfer = () => {
    const s = add("TITLE_ONLY", "Results", "Why: one set of weights can fit every loop", "Each row is one choice of calibration loop. Each column is the loop where we measure the output error of the quantized layer. One means as good as weights calibrated for that very loop. Read the row for loop 1: the further away the loop, the worse the fit. The bottom row uses all loops. It stays within a few percent of one nearly everywhere, and is sometimes below one, because it sees more data. So a separate set of weights for every loop would bring almost nothing, and the single set is enough. The largest gap is Huginn in its first two loops.");
    [["ouro1.4b", 0.6, 5.3], ["huginn3.5b", 6.5, 6.25]].forEach(([m, x, w]) => {
      const d = J(m, "exp6_transfer"), n = MODELS.find((q) => q[0] === m), L = d.loops.map(String);
      T(s, `${n[1]}, ${n[2]} loops`, x, 1.45, w, 0.4, { bold: true, fontSize: 18 });
      const rows = [["rtn", "No calibration"], ...L.map((l) => [l, `Loop ${l}`]), ["bal", "All loops"]];
      const val = (k, j) => med(d.sites.map((q) => q.err[k][j] / q.err[L[j]][j]));
      const c0 = 1.65, cw = (w - c0) / L.length;
      s.addTable([[head("Calibrated on"), ...L.map((l) => head(`in loop ${l}`.replace("in loop ", L.length > 4 ? "" : "loop "), M))],
        ...rows.map(([k, t]) => [cell(t, { bold: k === "bal" }), ...L.map((_, j) => { const v = val(k, j); return cell(v.toFixed(2), { align: "center", bold: k === "bal", fill: { color: shade(v) }, color: v > 1.7 ? C.background1 : C.text1 }); })])],
        { x, y: 2.3, w, colW: [c0, ...L.map(() => cw)], rowH: L.length > 4 ? 0.37 : 0.48, objectName: `Transfer ${n[1]}` });
      T(s, "Output error measured in loop:", x + c0, 1.93, w - c0, 0.32, { fontSize: 14, color: C.accent5, align: "center" });
    });
    T(s, [{ text: "All loops together: close to 1 everywhere. ", options: { bold: true, color: C.accent1 } }, { text: "Separate weights for each loop would gain almost nothing. Weights fitted to loop 1 get worse the further they are used from it." }], 0.6, 6.0, 12.1, 0.8, { fontSize: 17 });
    foot(s, "Output error of 4-bit layers, divided by the error of weights calibrated on that same loop. Median over the layers we measured.");
  };

  // which parts of the block lose accuracy
  A.parts = () => {
    const E = X("exp6_parts"), kinds = ["adapter", "attention in", "attention out", "MLP in", "MLP out"];
    const s = add("TITLE_ONLY", "Results", "Which layers gain from calibration", "Here we quantize only one kind of layer and keep the rest in BF16. The large bars differ per model. In Ouro 1.4B it is the last MLP layer, in Ouro 2.6B and R-Llama the attention inputs. In R-Llama and Huginn it is also the adapter, the small layer that mixes the original input back into the state in every loop. It is tiny, but it runs in every loop, right at the entrance of the block. Calibration fixes most of it. The small bars on Huginn are noise: they go in both directions.");
    const show = [["ouro1.4b", 0.5], ["rllama1.4b", 4.65], ["huginn3.5b", 8.8]];
    show.forEach(([m, x], q) => {
      const i = MODELS.findIndex((z) => z[0] === m), r = E[i].rows.filter((z) => z.what === "kind"), ks = kinds.filter((k) => r.some((z) => z.name === k));
      T(s, LN[i], x + 0.1, 1.45, 4, 0.4, { bold: true, fontSize: 18 });
      bars(s, [["No calibration", "rtn"], ["All loops", "bal"]].map(([name, k]) => ({ name, labels: ks, values: ks.map((z) => r3(r.find((y) => y.name === z)[k].dnll[0])) })), x, 1.85, 4.05, 4.0,
        { chartColors: [C.accent5, C.accent1], catAxisLabelFontSize: 11, dataLabelFontSize: 10, dataLabelFormatCode: "0.000", valAxisLabelFormatCode: "0.00", valAxisTitle: "ΔNLL vs BF16", showValAxisTitle: q === 0, catAxisLabelPos: "low" });
    });
    T(s, [{ text: "The adapter is small but runs in every loop. ", options: { bold: true, color: C.accent1 } }, { text: "It mixes the input back into the state, and it causes most of Huginn's loss. Calibration removes more than half of that." }], 0.6, 6.0, 12.1, 0.8, { fontSize: 17 });
    foot(s, "Only the named layers use 4-bit weights; everything else is BF16. WikiText-2 test.");
  };

  // same model, other loop counts
  A.loops = () => {
    const E = [["ouro1.4b", J("ouro1.4b", "exp8_loops")], ["huginn3.5b", J("huginn3.5b", "exp8_loops")]];
    const s = add("TITLE_ONLY", "Results", "Is it really the loop count? Change only T", "The models differ in many ways, so this is the control experiment. We take one model and change only the number of loops. Left, Huginn with the weight schedule: at 4 and 8 loops the even schedule wins, at 16 they are equal, and at 32 and 64 loops the late schedule wins. Early bits never help beyond 4 loops. Right, the cache: the rule that the second half of the loops stores nothing is a disaster with 4 loops and free with 32. So it is the number of loops, and with it how settled the state is, that decides. Ouro 1.4B from 2 to 8 loops shows the same trend for early against late, but never reaches the point where late beats even.");
    const r = E[1][1].rows, Ts = [...new Set(r.map((x) => x.T))], y = (n) => Ts.map((t) => Math.max(r3(r.find((x) => x.T === t && x.config === n).dnll[0]), 0));
    T(s, "Huginn-3.5B, weights: 5 bits read per loop", 0.6, 1.45, 6, 0.4, { bold: true, fontSize: 18 }); T(s, "Huginn-3.5B, cache: ΔNLL vs BF16", 6.95, 1.45, 5.8, 0.4, { bold: true, fontSize: 18 });
    lines(s, [["Extra bits first", "8 bits in the first quarter"], ["Same in every loop", "5 bits in every loop"], ["Extra bits last", "8 bits in the last quarter"]].map(([name, k]) => ({ name, labels: Ts.map(String), values: y(k) })), 0.5, 1.85, 6.0, 4.0,
      { chartColors: [C.accent4, C.accent5, C.accent1], valAxisTitle: "ΔNLL vs BF16", valAxisMinVal: 0, valAxisLabelFormatCode: "0.00", showCatAxisTitle: true, catAxisTitle: "number of loops T", legendFontSize: 12 });
    s.addTable([[head("Loops T →"), ...Ts.map((t) => head(t, R))], ...[["3 bits, each loop alone", "3-bit cache, each loop alone"], ["Differences, 3 bits", "difference cache, 3 bits"], ["Differences, 2nd half stores nothing", "difference cache, second half stores nothing"]]
      .map(([n, k], i) => [cell(n), ...Ts.map((t) => { const v = r.find((x) => x.T === t && x.config === k).dnll[0]; return cell(sg(v), Object.assign({ bold: i === 2, color: i === 2 ? (v > 0.05 ? C.accent2 : C.accent1) : C.text1 }, R)); })])],
      { x: 6.95, y: 2.05, w: 5.8, colW: [1.7, 0.82, 0.82, 0.82, 0.82, 0.82], rowH: [0.5, 0.62, 0.62, 0.85], objectName: "Cache by T" });
    T(s, [{ text: "Orange to blue: ", options: { bold: true } }, { text: "storing nothing in the second half goes from unusable at 4 loops to free at 32." }], 6.95, 5.0, 5.8, 0.8, { fontSize: 16 });
    T(s, [{ text: "More loops make both tricks work, in the same model. ", options: { bold: true, color: C.accent1 } }, { text: "Late bits overtake even bits between 16 and 32 loops. With 2 to 8 loops, Ouro-1.4B never gets there." }], 0.6, 6.0, 12.1, 0.8, { fontSize: 17 });
    foot(s, "Huginn was trained with 32 loops on average. BF16 at the same T is the reference. 32 windows.");
  };

  // why the difference cache is built this way
  A.cacheWhy = () => {
    const E = X("exp6_cache"), fl = (v) => (v === null ? null : Math.max(r3(v), 0));
    const s = add("TITLE_ONLY", "Results", "Predict from what was stored, not the original", "Two design checks for the cache. Left: what do we predict from? In the open-loop version, the difference is taken to the original values of the previous loop. The decoder does not have those, so every loop adds its own error on top, and the loss is about 5 to 260 times larger. The closed-loop version uses the rebuilt values. Fitting alpha helps the 4-loop models by about a third and makes no difference with 32 loops, where alpha is close to one anyway. Right: we give only one loop a coarse 2-bit cache. With 32 loops only the last one matters. With 4 loops every loop matters, the first and the last most. This is why the number of bits should depend on the loop.");
    T(s, "Three ways to predict, same bits", 0.6, 1.45, 6, 0.4, { bold: true, fontSize: 18 });
    const g = (i, how) => (E[i] ? fl(E[i].rows.find((r) => r.what === "design" && r.name === "chosen" && r.how === how).dnll[0]) : null);
    bars(s, [["From the original (open loop)", "open loop, fitted alpha"], ["From the stored one, α = 1", "closed loop, alpha = 1"], ["From the stored one, fitted α", "closed loop, fitted alpha"]].map(([name, h]) => ({ name, labels: K.SN, values: MODELS.map((_, i) => g(i, h)) })), 0.5, 1.85, 6.6, 4.1,
      { chartColors: [C.accent5, C.accent6, C.accent1], valAxisTitle: "ΔNLL vs BF16", valAxisMinVal: 0, dataLabelFormatCode: "0.000", valAxisLabelFormatCode: "0.00", legendFontSize: 11, catAxisLabelFontSize: 11, dataLabelFontSize: 10 });
    T(s, "Only one loop's cache at 2 bits", 7.4, 1.45, 5.3, 0.4, { bold: true, fontSize: 18 });
    const pos = (i, p) => { const n = MODELS[i][2], k = p === "first" ? 1 : p === "half" ? n / 2 : n; const r = E[i] && E[i].rows.find((z) => z.what === "loop" && z.name === k); return r ? r.dnll[0] : null; };
    s.addTable([[head("Coarse loop"), head("first", R), head("middle", R), head("last", R)], ...MODELS.map((_, i) => [cell(LN[i]), ...["first", "half", "last"].map((p) => { const v = pos(i, p); return cell(v === null ? "–" : sg(v), Object.assign({ bold: v > 0.05, color: v > 0.05 ? C.accent2 : C.text1 }, R)); })])],
      { x: 7.4, y: 2.0, w: 5.35, colW: [2.3, 0.95, 1.1, 1.0], rowH: 0.48, objectName: "Coarse loop" });
    T(s, "ΔNLL. Orange: more than 0.05 lost.", 7.4, 2.15 + 0.48 * (MODELS.length + 1), 5.3, 0.35, { fontSize: 14, color: C.accent5 });
    T(s, [{ text: "Errors pile up if we predict from values the decoder does not have. ", options: { bold: true, color: C.accent1 } }, { text: "And the loops are not equally sensitive: with 32 loops only the last one needs care." }], 0.6, 6.05, 12.1, 0.75, { fontSize: 17 });
    foot(s, "BF16 weights, WikiText-2 test. Left: the cache setting chosen for each model in the combined result.");
  };

  // error after every loop
  A.traj = () => {
    const s = add("TITLE_ONLY", "Results", "Error after every loop, part by part", "This is the error of the hidden state compared with the BF16 run, after every loop. In Huginn, the two single-loop caches and the plain weights keep adding error. The full method in blue rises first, then falls, and drops again in the last four loops, where the weights are read at 8 bits. In Ouro 1.4B nothing has time to fade: the full method ends at the same error as plain 4-bit weights, but with a cache five times smaller. That matches the perplexities in the combined table.");
    const cf = [["W4 plain + 3-bit cache", "W4 plain, 3-bit cache", C.accent2], ["W4 plain", "W4 plain", C.accent5], ["W4 calibrated", "W4 calibrated", C.accent6], ["difference cache", "Difference cache only", C.accent3], ["full method", "Full method", C.accent1]];
    [["ouro1.4b", 0.5, 5.2], ["huginn3.5b", 5.9, 6.9]].forEach(([m, x, w], q) => {
      const d = J(m, "exp6_traj"), i = MODELS.findIndex((z) => z[0] === m);
      T(s, LN[i], x + 0.1, 1.45, w, 0.4, { bold: true, fontSize: 18 });
      lines(s, cf.map(([k, name]) => { const e = d.rows.find((r) => r.config === k).err; return { name, labels: e.map((_, j) => (q && j && (j + 1) % 4 ? " " : String(j + 1))), values: e.map(r3) }; }), x, 1.85, w, 4.15,
        { chartColors: cf.map((c) => c[2]), valAxisMinVal: 0, valAxisLabelFormatCode: "0.0", valAxisTitle: "relative error of the state", showCatAxisTitle: true, catAxisTitle: "loop", legendFontSize: 11, lineDataSymbolSize: q ? 4 : 7 });
    });
    T(s, [{ text: "Huginn: the 8-bit reads at the end pull the error down. ", options: { bold: true, color: C.accent1 } }, { text: "Ouro-1.4B: four loops are too few to recover, so the full method only matches plain W4, with a 5× smaller cache." }], 0.6, 6.05, 12.1, 0.75, { fontSize: 17 });
    foot(s, "Distance of the hidden state from the BF16 run, divided by its size. WikiText-2 test.");
  };

  // leave one part out
  A.drop = () => {
    const E0 = X("exp6_drop"), ix = MODELS.map((_, i) => i).filter((i) => E0[i]), E = ix.map((i) => E0[i]), ML = ix.map((i) => LN[i]);
    const s = add("TITLE_ONLY", "Results", "Leave one part out", "Each row removes one part from the full method. Orange marks the removal that hurts most. Storing differences is the most important part in every model. Calibration is second, except in Huginn, where late bits are. Late bits matter for the 32-loop models, as expected. For the 4-loop models we tried the opposite and added late bits. It does help there too, by about 0.04, because the weights then read 5 bits on average instead of 4. We left it out because plain 5-bit weights do better for the same reads.");
    const cf = [["Full method", "full method"], ["Without all-loop calibration", "without calibration"], ["Without differences (3 bits, each loop alone)", "without differences (3 bits, each loop alone)"], ["Without late bits (32 loops)", "without late bits"], ["With late bits added (4 loops)", "with late bits added"], ["Without any cache quantization", "without cache quantization"], ["Without any weight quantization", "without weight quantization"]];
    const g = (i, k) => { const r = E[i] && E[i].rows.find((z) => z.config === k); return r ? r.dnll[0] : null; };
    const worst = ML.map((_, i) => Math.max(...cf.slice(1).map(([, k]) => g(i, k) ?? -1)));
    s.addTable([[head("ΔNLL vs BF16"), ...ML.map((n) => head(n, R))], ...cf.map(([n, k], q) => [cell(n, { fontSize: 16, bold: q === 0 }), ...ML.map((_, i) => { const v = g(i, k); return cell(v === null ? "–" : sg(v), Object.assign({ fontSize: 16, bold: q === 0 || v === worst[i], color: q === 0 ? C.accent1 : v === worst[i] ? C.accent2 : C.text1 }, R)); })])],
      { x: 0.6, y: 1.6, w: 12.15, colW: [4.15, ...ML.map(() => 8.0 / ML.length)], rowH: 0.5, objectName: "Leave one out" });
    T(s, [{ text: "Storing differences matters most, in every model. ", options: { bold: true, color: C.accent1 } }, { text: "Without it the loss is 2 to 10 times larger, with a cache of the same size or larger. Calibration or late bits come second." }], 0.6, 5.85, 12.1, 0.8, { fontSize: 17 });
    foot(s, "WikiText-2 test. Orange: the removal that hurts most.");
  };
  // our change: result
  const WT = "weighted, 4 layer groups";
  const buds = (r) => r.rows.filter((x) => x.name === "hand-made").map((x) => x.budget).sort((a, b) => a - b);
  const pick = (r, n, b) => r.rows.find((x) => x.name === n && x.budget === b);
  const three = (s, r, x, w) => bars(s, [["Hand-made pattern", "hand-made"], ["Equal weights", "automatic"], ["Measured weights", WT]].map(([name, k]) => ({ name, labels: buds(r).map((b) => `${b.toFixed(1)} bits`), values: buds(r).map((b) => r3(pick(r, k, b).dnll[0])) })), x, 1.85, w, 4.1,
    { chartColors: [C.accent5, C.accent6, C.accent1], valAxisTitle: "ΔNLL vs BF16", valAxisMinVal: 0, dataLabelFormatCode: "0.000", valAxisLabelFormatCode: "0.00", dataLabelFontSize: 10, legendFontSize: 12 });
  A.auto = () => {
    const E = X("exp9_bits"), ok = MODELS.map((_, i) => i).filter((i) => E[i]);
    const s = add("TITLE_ONLY", "Results", K.NOTES.autoTitle, K.NOTES.auto);
    T(s, "Ouro-1.4B at five cache budgets", 0.6, 1.45, 6, 0.4, { bold: true, fontSize: 18 });
    three(s, E[0], 0.5, 5.9);
    T(s, "Smallest and middle budget; blue = picked", 6.6, 1.45, 6, 0.4, { bold: true, fontSize: 18 });
    const P = X("exp9_bits_pick3"), N3 = ["hand-made", "automatic", WT];
    const rows = ok.flatMap((i) => { const h = buds(E[i]); return [0, Math.floor(h.length / 2)].map((q) => [i, h[q]]); }).filter(([i, b]) => pick(E[i], WT, b));
    const chosen = (i, b) => { if (!P[i]) return null; const c = N3.map((n) => [n, pick(P[i], n, b)]).filter((z) => z[1]); return c.length === 3 ? c.sort((u, v) => u[1].dnll[0] - v[1].dnll[0])[0][0] : null; };
    const z = { fontSize: 14 };
    s.addTable([[head("Model"), head("Bits", R), head("Hand-made", R), head("Equal weights", R), head("Measured weights", R)],
      ...rows.map(([i, b]) => [cell(K.SN[i], z), cell(b.toFixed(2), { ...R, ...z }), ...N3.map((n) => cell(sg(pick(E[i], n, b).dnll[0]), { ...R, ...z, ...(chosen(i, b) === n ? { bold: true, color: C.accent1, fill: { color: "E3EEFB" } } : {}) }))])],
      { x: 6.6, y: 1.95, w: 6.15, colW: [1.3, 0.65, 1.15, 1.35, 1.7], rowH: 0.35, objectName: "Bit plans" });
    T(s, hl(K.NOTES.autoLine), 0.6, 6.05, 12.1, 0.75, { fontSize: 17 });
    foot(s, "ΔNLL vs BF16 on the WikiText-2 test set, BF16 weights. Blue cell: the plan that was best on held-out training text, which is the one we would use.");
  };

  A.why = () => {
    const i = MODELS.findIndex((m) => m[0] === "ouro2.6b"), r = J("ouro2.6b", "exp9_bits");
    const s = add("TITLE_ONLY", "Results", "Why the weights are needed", K.NOTES.why);
    T(s, "Ouro-2.6B at five cache budgets", 0.6, 1.45, 6, 0.4, { bold: true, fontSize: 18 });
    three(s, r, 0.5, 6.2);
    const W = (k, q, w) => r[k]["4"][`${q}${w}`], base = Math.min(...["k", "v"].flatMap((w) => [0, 3].flatMap((q) => W("measured", q, w))));
    T(s, "Measured weight of a key error, by loop", 7.0, 1.45, 5.75, 0.4, { bold: true, fontSize: 18 });
    const tint = (v) => (v > 12 ? "F9C3A3" : v > 6 ? "FCE0CF" : "FFFFFF");
    const row = (n, k, q) => [cell(n), ...W(k, q, "k").map((v, t) => (k === "measured_stale" && t === 0 ? cell("–", M) : cell((v / base).toFixed(1), { align: "center", fill: { color: tint(v / base) } })))];
    s.addTable([[head("Keys of Ouro-2.6B"), ...[1, 2, 3, 4].map((t) => head(`loop ${t}`, M))], row("First quarter of layers, rounded", "measured", 0), row("First quarter, nothing stored", "measured_stale", 0), row("Second quarter, rounded", "measured", 1), row("Second quarter, nothing stored", "measured_stale", 1), row("Last quarter of layers, rounded", "measured", 3), row("Last quarter, nothing stored", "measured_stale", 3)],
      { x: 7.0, y: 2.0, w: 5.75, colW: [2.75, 0.75, 0.75, 0.75, 0.75], rowH: 0.46, objectName: "Measured weights" });
    T(s, "Output change per unit of relative error; smallest = 1.", 7.0, 5.4, 5.75, 0.4, { fontSize: 14, color: C.accent5 });
    T(s, hl(K.NOTES.whyLine), 0.6, 6.05, 12.1, 0.75, { fontSize: 17 });
    foot(s, "Equal weights was our first version. It passed on Ouro-1.4B and failed on this model's test set; the measured weights were then designed on training text of both Ouro models.");
  };

  // gradient weighting: tried, did not help
  A.grad = () => {
    const P = J("ouro1.4b", "exp9_bits_pick"), G7 = X("exp7_weighted");
    const s = add("TITLE_ONLY", "Results", "Weighting by the loss gradient did not help", K.NOTES.grad);
    const bud = [...new Set(P.rows.map((x) => x.budget))].sort((a, b) => a - b);
    T(s, "Cache bits: stronger gradient weight, more loss", 0.6, 1.45, 6.3, 0.4, { bold: true, fontSize: 18 });
    bars(s, [["No gradient (used)", "automatic", C.accent1], ["Gradient^0.25", "automatic, power 0.25"], ["Gradient^0.5", "automatic, power 0.5"], ["Full gradient", "automatic, power 1"]].map(([name, k]) => ({ name, labels: bud.map((b) => `${b.toFixed(1)} bits`), values: bud.map((b) => r3(P.rows.find((x) => x.name === k && x.budget === b).dnll[0])) })), 0.5, 1.85, 6.2, 4.1,
      { chartColors: [C.accent1, C.accent6, C.accent4, C.accent2], valAxisTitle: "ΔNLL vs BF16", valAxisMinVal: 0, dataLabelFormatCode: "0.00", valAxisLabelFormatCode: "0.0", dataLabelFontSize: 10, legendFontSize: 12 });
    T(s, "Calibration: gradient-weighted samples", 7.05, 1.45, 5.7, 0.4, { bold: true, fontSize: 18 });
    const rows = [];
    MODELS.forEach((_, i) => [4, 3].forEach((b) => { const e = G7[i] && G7[i].eval.test, g = e && e[`gradtok_w${b}`]; if (g) rows.push([LN[i], `${b}`, g.vs_bal, K.mean(e[`bal_w${b}`].lambada), K.mean(g.lambada)]); }));
    s.addTable([[head("Model"), head("Weight bits", R), head("Change in NLL", R), head("LAMBADA, %", R)], ...rows.map(([n, b, d, l0, l1]) => [cell(n), cell(b, R), cell(sg(d[0]), Object.assign({ bold: d[2] < 0 || d[1] > 0, color: d[2] < 0 ? C.accent1 : d[1] > 0 ? C.accent2 : C.text1 }, R)), cell(`${(100 * l0).toFixed(1)} → ${(100 * l1).toFixed(1)}`, R)])],
      { x: 7.05, y: 2.0, w: 5.7, colW: [1.95, 1.05, 1.3, 1.4], rowH: 0.4, objectName: "Gradient calibration" });
    T(s, hl(K.NOTES.gradLine), 0.6, 6.05, 12.1, 0.75, { fontSize: 17 });
    foot(s, "Left: Ouro-1.4B, 32 held-out training windows. Right: test set, against equal loop weights. Idea from GuidedQuant [12]. Blue/orange: the interval excludes zero.");
  };
  return A;
};
