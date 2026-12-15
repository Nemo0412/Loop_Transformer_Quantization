// Slides 9 onward: schedule, cache, combined result, GSM8K, limits, take-aways, references.
module.exports = ({ K, A, X3, X4, X5, G, fx }) => {
  const { pres, C, S, MODELS, NAMES, LN, r3, add, T, body, bars, foot, badge, cell, head } = K;
  const R = { align: "right" };
  const range = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);
  const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  let s;

  const F = {};
  F.e2 = () => {
  const at5 = (i, kind) => {
    const r = X3[i]; if (!r) return null;
    const n = r.T / 4, want = kind === "early" ? range(1, n) : range(r.T - n + 1, r.T);
    const row = r.rows.find((x) => (kind === "uniform" ? x.kind === "uniform" && x.read_bits === 5 : x.kind !== "uniform" && x.hi && eq(x.hi, want)));
    return row ? r3(row.dnll[0]) : null;
  };
  s = add("CHART_TEXT", "Results", "Effect 2: late bits pay off only with many loops", "All three bars read five bits per weight per loop on average, so the weight traffic is the same. Blue spends the extra bits in the last quarter of the loops, yellow in the first quarter, grey spreads them evenly. With 32 loops, the late schedule is close to lossless and the early one gains nothing, which is what the error-decay plot predicted. With 4 loops, spreading the bits evenly is clearly better, because there are too few loops left to repair anything. LoopedMoE with 8 loops is in between: late is twice as good as early, but even is still slightly ahead. Note the late schedule stores 8 bits per weight; it saves reads, not storage.");
  bars(s, [["Extra bits in the first quarter", "early"], ["Same bits in every loop", "uniform"], ["Extra bits in the last quarter", "late"]].map(([name, k]) => ({ name, labels: LN, values: MODELS.map((_, i) => at5(i, k)) })),
    0.5, 1.5, 8.2, 5.3, { chartColors: [C.accent4, C.accent5, C.accent1], valAxisTitle: "ΔNLL vs BF16 (lower is better)", valAxisMinVal: 0, dataLabelFormatCode: "0.000", legendFontSize: 12, catAxisLabelFontSize: 12, valAxisLabelFormatCode: "0.00" });
  body(s, [["T=32: spend late", "Late bits are nearly lossless. Early bits change nothing, because their benefit is forgotten."], ["T=4: spend evenly", "Too few loops are left to repair an error, so plain 5-bit wins."], ["T=8: in between", "Late beats early by 2×, and even bits stay slightly ahead."], ["Cost", "It saves weight reads, not storage."]]);
  foot(s, "All bars read 5 bits per weight per loop on average. RTN weights, nested 4 + 4 bits.");

  };
  F.e3 = () => {
  const row = (i, f) => (X4[i] ? X4[i].rows.find(f) : null), d0 = (r) => (r ? r3(r.dnll[0]) : null);
  const d3 = (i) => d0(row(i, (x) => x.kind === "direct" && x.bits.every((b) => b === 3)));
  const del3 = (i) => d0(row(i, (x) => x.kind === "delta" && x.bits[0] === 4 && (MODELS[i][2] === 4 ? x.bits.join() === "4,3,3,2" : x.bits.slice(1).every((b) => b === 3))));
  const cheap = (i, kinds, lim = 0.05) => { if (!X4[i]) return null; const c = X4[i].rows.filter((x) => kinds.includes(x.kind) && x.dnll[0] <= lim).sort((a, b) => a.avg_bits - b.avg_bits); return c[0] || null; };
  s = add("TITLE_ONLY", "Results", "Effect 3: cache differences beat separate copies", "Left: both bars use about three bits per cached value. Storing differences is better in every model, and with 32 loops the loss is gone. Right: how few bits we can use before the log-likelihood loss passes 0.05, among the settings we tried. With 4 or 8 loops we save about one bit. With 32 loops we need less than one bit per value on average, because after the first 4 to 12 loops nothing is stored at all: the prediction from the previous loop is good enough. A simpler idea is to stop updating the cache after loop 8. That costs about 1.1 bits and loses 0.03 to 0.06, so storing the differences is better at fewer bits.");
  T(s, "Same budget, about 3 bits per value", 0.6, 1.45, 6.5, 0.4, { bold: true, fontSize: 18 });
  bars(s, [{ name: "Each loop alone, 3 bits", labels: K.SN, values: MODELS.map((_, i) => d3(i)) }, { name: "Difference from the previous loop", labels: K.SN, values: MODELS.map((_, i) => del3(i)) }],
    0.5, 1.85, 6.9, 4.9, { chartColors: [C.accent5, C.accent1], valAxisTitle: "ΔNLL vs BF16", valAxisMinVal: 0, dataLabelFormatCode: "0.000", legendFontSize: 12, catAxisLabelFontSize: 12, valAxisLabelFormatCode: "0.00" });
  T(s, "Fewest cache bits with ΔNLL below 0.05", 7.75, 1.45, 5.1, 0.4, { bold: true, fontSize: 18 });
  const b2 = (r) => (r ? `${r.avg_bits.toFixed(2)}` : "above 4");
  s.addTable([[head("Model"), head("Each loop alone", R), head("Difference", R)], ...MODELS.map(([, n], i) => [cell(n), cell(X4[i] ? b2(cheap(i, ["direct"])) : "–", R), cell(X4[i] ? b2(cheap(i, ["delta"])) : "–", Object.assign({ bold: true, color: C.accent1 }, R))])],
    { x: 7.75, y: 2.0, w: 5.0, colW: [2.0, 1.6, 1.4], rowH: 0.48, objectName: "Cheapest cache" });
  T(s, [{ text: "T=32: less than 1 bit per value", options: { bold: true, color: C.accent1, breakLine: true } }, { text: "Later loops store nothing; the prediction alone is good enough.", options: { breakLine: true, paraSpaceAfter: 10 } }, { text: "T=4 and T=8: saves about 1 bit", options: { bold: true, color: C.accent1, breakLine: true } }, { text: "The loops still differ, so every loop must store something." }], 7.75, 5.05, 5.0, 1.75, { fontSize: 16 });
  foot(s, "BF16 weights. Only settings from our sweep are compared. Bits include the scale factors, averaged over loops.");

  };
  F.combined = () => {
  const C5 = (i, n) => (X5[i] ? X5[i].rows.find((r) => r.config === n) : null);
  s = add("TITLE_ONLY", "Results", "All together: the full method", K.NOTES.combined);
  const pp = (i, n, o) => { const r = C5(i, n); return cell(r ? `${r.ppl.toFixed(2)} / ${(100 * r.lambada).toFixed(1)}` : "–", Object.assign({ fontSize: 14 }, R, o)); };
  const CB = [["W4 plain", "W4 RTN"], ["W4, all-loop calibration", "W4 loop-cal"], ["W4 plain + 3-bit cache", "W4 RTN + KV3 direct"], ["Full method", "full"], ["Full, measured weights", "full, weighted bits"]];
  s.addTable([[head("Model"), head("BF16", R), ...CB.map(([t]) => head(t, R)), head("Cache bits", R)],
    ...MODELS.map((_, i) => [cell(LN[i], { bold: true }), pp(i, "BF16"), ...CB.map(([, k], q) => pp(i, k, q > 2 ? { bold: true, color: C.accent1 } : {})), cell(C5(i, "full").kv_avg_bits.toFixed(2), R)])],
    { x: 0.6, y: 1.5, w: 12.15, colW: [2.35, 1.5, 1.55, 1.65, 1.7, 1.55, 1.6, 0.85].map((v) => (v * 12.15) / 12.75), rowH: [0.65].concat(MODELS.map(() => 0.5)), objectName: "Combined" });
  T(s, "Each cell: WikiText-2 perplexity / LAMBADA accuracy in %. “Cache bits” is for the two full columns.", 0.6, 2.3 + 0.5 * MODELS.length, 12, 0.3, { fontSize: 13, color: C.accent5 });
  T(s, K.NOTES.combinedLines.flatMap(([h, t], i, all) => [{ text: h + " ", options: { bold: true, color: C.accent1 } }, { text: t, options: { breakLine: i < all.length - 1, paraSpaceAfter: 6 } }]), 0.6, 5.3, 12.1, 1.4, { fontSize: 17 });
  foot(s, "Full method: W4 calibrated on all loops + difference cache; with 8 or 32 loops also 8-bit weight reads in the last 2 or 4 loops (8 bits stored).");

  };
  F.gsm = () => {
    const GS = MODELS.map(([m]) => K.J(m, "exp5_gsm8k")), ok = MODELS.map((_, i) => i).filter((i) => GS[i] && GS[i].rows.length >= 3);
    const cf = [["BF16", "BF16"], ["W4 plain", "W4 RTN"], ["W4 calibrated", "W4 loop-cal"], ["W4, 3-bit cache, each loop alone", "W4 RTN + KV3 direct"], ["Full, 3-bit cache", "full"], ["Full, 3-bit cache, measured weights", "full, weighted bits"], ["Full, 4-bit cache", "full, 4-bit cache"], ["Full, 4-bit cache, measured weights", "full, weighted bits, 4-bit cache"]];
    const g = (i, k) => { const r = GS[i].rows.find((x) => x.config === k); return r && r.hits.length === 200 ? r3(100 * r.gsm8k) : null; };
    s = add("TITLE_ONLY", "Results", "All together on GSM8K: differences hold", K.NOTES.gsm);
    const ou = ok;
    bars(s, ou.map((i) => ({ name: LN[i], labels: cf.map((c) => c[0]), values: cf.map((c) => g(i, c[1])) })), 0.5, 1.45, 12.2, 3.85, { chartColors: [C.accent1, C.accent6, C.text2], valAxisTitle: "accuracy (%)", dataLabelFormatCode: "0.0", dataLabelFontSize: 12, valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 20, catAxisLabelFontSize: 12 });
    T(s, K.NOTES.gsmLines.flatMap(([h, t], i, all) => [{ text: h + " ", options: { bold: true, color: C.accent1 } }, { text: t, options: { breakLine: i < all.length - 1, paraSpaceAfter: 5 } }]), 0.6, 5.4, 12.1, 1.4, { fontSize: 16 });
    foot(s, "200 problems, 8-shot chain of thought, greedy decoding. One standard error is about 3 points. Missing bars: not run. Bits without scale factors.");
  };
  F.write = () => {
  const out = K.path.join(__dirname, "loop_quant.pptx");
  pres.writeFile({ fileName: out }).then(() => K.applyTheme(out, K.THEME)).then(() => console.log("written"));
  };
  return F;
};
