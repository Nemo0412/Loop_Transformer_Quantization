// The method section: one slide per base technique, then our change. Worked examples can be checked by hand.
module.exports = ({ K, X4, fx }) => {
  const { pres, C, S, J, MODELS, add, T, foot, cell, head } = K;
  const R = { align: "right" }, M = { align: "center" };
  const panel = (s, x, y, w, h, name) => s.addShape(S.roundRect, { x, y, w, h, rectRadius: 0.05, fill: { color: C.background2 }, line: { type: "none" }, objectName: name });
  const bx = (s, t, x, y, w, h, fill, color, o = {}) => s.addText(t, Object.assign({ x, y, w, h, shape: S.roundRect, rectRadius: 0.06, fill: { color: fill }, color: color || C.background1, fontSize: 16, bold: true, align: "center", valign: "middle", margin: 3, objectName: typeof t === "string" ? t.slice(0, 30) : "Box" }, o));
  const ar = (s, x, y, w, h = 0, o = {}) => s.addShape(S.line, Object.assign({ x, y, w, h, line: { color: C.accent5, width: 2, endArrowType: "triangle" } }, o));
  const lead = (s, rows, x, y, w, h, o = {}) => T(s, rows.flatMap(([a, b], i) => [{ text: a, options: { bold: true, color: C.accent1, breakLine: true } }, { text: b, options: { breakLine: i < rows.length - 1, paraSpaceAfter: 12 } }]), x, y, w, h, Object.assign({ fontSize: 17 }, o));
  let s;
  const F = {};

  F.gptq = () => {
  s = add("TITLE_ONLY", "Method", "Background: GPTQ rounds weights as a team", "Everything on the weight side builds on GPTQ. Plain rounding treats each weight alone. GPTQ looks at what the layer outputs for sample inputs. It rounds one column of the weight matrix, then shifts the remaining weights to make up for the error, and goes on to the next column. The small example: two weights of 0.4, a grid of whole numbers, and two inputs that always move together. Plain rounding gives zero and loses the whole output. GPTQ rounds the first to zero, adds the missing 0.4 to the second, which becomes 0.8 and rounds to one. The output is 1.0 instead of 0.8. The shift is only right for inputs like the samples. So the choice of samples matters, and that is where the loop comes in.");
  lead(s, [["1  Keep the output, not the weights", "Minimize the output error ‖ΔW·x‖² over sample inputs x."], ["2  Round one column", "Write it to the 3- or 4-bit grid."], ["3  Shift its error to the next columns", "How much to shift depends on which inputs move together, stored in H = Σ x·xᵀ."], ["So the sample inputs decide the result", "The wrong samples give the wrong shifts."]], 0.6, 1.6, 5.7, 4.9);
  panel(s, 6.9, 1.55, 5.85, 4.95, "Example panel");
  T(s, "Example: two weights, a grid of whole numbers", 7.2, 1.75, 5.3, 0.4, { bold: true, fontSize: 18 });
  T(s, "The two inputs are always equal: x₁ = x₂ = 1", 7.2, 2.2, 5.3, 0.35, { fontSize: 15, color: C.accent5 });
  s.addTable([[head(""), head("w₁", M), head("w₂", M), head("output", M), head("error", M)],
    [cell("Original"), cell("0.4", M), cell("0.4", M), cell("0.8", M), cell("", M)],
    [cell("Round each alone"), cell("0", M), cell("0", M), cell("0", M), cell("0.8", Object.assign({ bold: true, color: C.accent2 }, M))],
    [cell("GPTQ: round w₁, shift 0.4"), cell("0", M), cell("0.8", M), cell("0.8", M), cell("0", M)],
    [cell("GPTQ: then round w₂"), cell("0", M), cell("1", M), cell("1.0", M), cell("0.2", Object.assign({ bold: true, color: C.accent1 }, M))]],
    { x: 7.2, y: 2.75, w: 5.25, colW: [2.45, 0.65, 0.65, 0.8, 0.7], rowH: [0.42, 0.5, 0.5, 0.5, 0.5], objectName: "GPTQ example" });
  T(s, "If the inputs did not move together, shifting the error would be wrong.", 7.2, 5.5, 5.25, 0.7, { fontSize: 16 });
  foot(s, "GPTQ [5]. “Plain” or “RTN” in later slides means rounding each weight alone.");

  };
  F.m1 = () => {
  s = add("TITLE_ONLY", "Method", "Method 1: collect samples from every loop", "An ordinary tool runs the sample text through the model once and records what each layer sees. For a looped model that is wrong if it only records the first loop, because the same weights are then used on the states of loops two to T, which look different. Trajectory calibration, from reference 1, records the inputs of every loop and adds them up in one matrix H. There is still only one set of weights. The choice that remains is how much each loop should count. The paper counts every token the same. We also tested giving each loop the same total weight.");
  const L = ["Loop 1", "Loop 2", "Loop 3", "Loop T"];
  L.forEach((t, i) => {
    const x = 0.7 + i * 2.0;
    bx(s, t, x, 1.75, 1.55, 0.8, C.accent1);
    if (i < 3) ar(s, x + 1.55, 2.15, 0.45);
    ar(s, x + 0.775, 2.55, 0, 0.6, { line: { color: C.accent1, width: 2, endArrowType: "triangle" } });
    bx(s, i < 3 ? ["x₁", "x₂", "x₃"][i] : [{ text: "x" }, { text: "T", options: { subscript: true } }], x + 0.25, 3.15, 1.05, 0.55, C.accent6, C.text1);
    ar(s, x + 0.775, 3.7, 0, 0.55);
  });
  bx(s, "H = Σ over loops and tokens of  weight × x·xᵀ", 0.7, 4.25, 7.55, 0.7, C.text2);
  ar(s, 4.475, 4.95, 0, 0.45);
  bx(s, "GPTQ → one set of 4-bit weights for all loops", 0.7, 5.4, 7.55, 0.7, C.accent1);
  lead(s, [["The problem", "The same weights see a different input distribution in every loop."], ["The base method", "Put the inputs of all loops into one H. The weights are still stored once."], ["What is left to choose", "How much should each loop, and each token, count?"]], 8.9, 1.7, 3.85, 4.6);
  foot(s, "Trajectory calibration [1]. We compare: loop 1 only, last loop only, all tokens equal, all loops equal.");

  };
  F.m2 = () => {
  s = add("TITLE_ONLY", "Method", "Method 2: read more bits in the last loops", "An error made early has many loops left to fade. An error made in the last loop goes straight to the output. RAMP uses this by running early loops in FP8 and the last ones in BF16. We do the same with one nested file. The first four bits give a coarse weight. The second four bits store what the first four missed. Early loops read only the first half. The last loops read both. In the example, 0.437 becomes 0.4 with four bits, and 0.440 with both halves. This saves reading, and memory bandwidth is the bottleneck when weights are read T times. It does not save disk space.");
  T(s, "One nested weight file", 0.6, 1.5, 6, 0.4, { bold: true, fontSize: 18 });
  bx(s, "First 4 bits: coarse value", 0.6, 2.0, 3.6, 0.75, C.accent6, C.text1); bx(s, "Next 4 bits: what was missed", 4.3, 2.0, 3.6, 0.75, C.accent1);
  s.addTable([[head("Example weight 0.437"), head("value read", R), head("error", R)], [cell("Early loops: first 4 bits"), cell("0.400", R), cell("0.037", R)], [cell("Last loops: 4 + 4 bits"), cell("0.400 + 0.040 = 0.440", R), cell("0.003", Object.assign({ bold: true, color: C.accent1 }, R))]],
    { x: 0.6, y: 3.05, w: 7.3, colW: [3.1, 3.0, 1.2], rowH: 0.46, objectName: "Nested example" });
  T(s, "Which loop reads what", 0.6, 4.85, 6, 0.4, { bold: true, fontSize: 18 });
  for (let i = 0; i < 8; i++) bx(s, i < 6 ? "4" : "8", 0.6 + i * 0.93, 5.35, 0.8, 0.7, i < 6 ? C.accent6 : C.accent1, i < 6 ? C.text1 : C.background1);
  T(s, "first loop", 0.6, 6.15, 2, 0.3, { fontSize: 14, color: C.accent5 }); T(s, "last loop", 5.9, 6.15, 2.0, 0.3, { fontSize: 14, color: C.accent5, align: "right" });
  lead(s, [["Why it can work", "Later loops correct an early error. Nothing corrects the last one."], ["What it saves", "Bits read per loop. The weights are read T times, so this is the real cost."], ["What it does not save", "Storage: the file holds both halves."]], 8.5, 1.55, 4.25, 4.8);
  foot(s, "RAMP [2] does this with FP8 and BF16. The grid step in the example is 0.1 for the first half and 0.0067 for the second.");

  };
  F.m3 = () => {
  s = add("TITLE_ONLY", "Method", "Method 3: store what changed in the cache", "Each loop writes keys and values for the same token. When the state converges, loop t looks a lot like loop t minus one. So we predict loop t from the rebuilt loop t minus one, using one scale factor alpha, and quantize only the difference. The difference has a small range, so the same three bits give a much finer grid. The prediction uses the rebuilt values and not the originals, because the decoder has only the rebuilt ones. That way both sides make the same prediction and errors do not pile up. The table shows the squared error of the last loop's cache at three bits. On the right, the more a model converges, the larger the gain.");
  T(s, "Each loop alone", 0.6, 1.5, 5, 0.4, { bold: true, fontSize: 18 });
  bx(s, "Keys, values: loop t", 0.6, 2.0, 2.6, 0.7, C.accent5); ar(s, 3.2, 2.35, 0.55); bx(s, "3 bits", 3.8, 2.0, 1.3, 0.7, C.accent5); ar(s, 5.1, 2.35, 0.55); bx(s, "Cache", 5.7, 2.0, 1.3, 0.7, C.background2, C.text1);
  T(s, "Difference from the previous loop", 0.6, 3.05, 6, 0.4, { bold: true, fontSize: 18 });
  bx(s, "Keys, values: loop t", 0.6, 3.55, 2.6, 0.7, C.accent1); ar(s, 3.2, 3.9, 0.55); bx(s, "3 bits", 3.8, 3.55, 1.3, 0.7, C.accent1); ar(s, 5.1, 3.9, 0.55); bx(s, "Cache", 5.7, 3.55, 1.3, 0.7, C.background2, C.text1);
  bx(s, "minus α × rebuilt loop t−1", 0.6, 4.75, 3.15, 0.65, C.accent6, C.text1);
  ar(s, 1.9, 4.25, 0, 0.5, { line: { color: C.accent1, width: 2, beginArrowType: "triangle" } });
  T(s, [{ text: "α: ", options: { bold: true } }, { text: "one number per layer, loop, and K or V, fitted on training text.", options: { breakLine: true, paraSpaceAfter: 6 } }, { text: "0 bits: ", options: { bold: true } }, { text: "once the loops barely differ, store nothing and use the prediction." }], 0.6, 5.65, 6.5, 1.1, { fontSize: 16 });
  const nm = (i, k) => (X4[i] ? X4[i].nmse[k].at(-1) : null);
  T(s, "Squared cache error at 3 bits, last loop", 7.7, 1.5, 5.1, 0.4, { bold: true, fontSize: 18 });
  s.addTable([[head("Model"), head("Each loop alone", R), head("Difference", R), head("Ratio", R)],
    ...MODELS.map(([, n], i) => { const a = nm(i, "direct3"), b = nm(i, "delta3"); return [cell(n), cell(fx(a), R), cell(b === null ? "–" : b < 1e-3 ? b.toExponential(0).replace("e-", "e−") : fx(b, 4), R), cell(a && b ? `${a / b < 1000 ? Math.round(a / b) : (1000 * Math.round(a / b / 1000)).toLocaleString("en-US")}×` : "–", Object.assign({ bold: true }, R))]; })],
    { x: 7.7, y: 2.0, w: 5.05, colW: [1.75, 1.25, 1.15, 0.9], rowH: [0.6].concat(MODELS.map(() => 0.46)), objectName: "Cache error" });
  T(s, "Relative to the energy of the original keys and values. With differences, loop 1 uses 4 bits.", 7.7, 5.2, 5.05, 0.7, { fontSize: 14, color: C.accent5 });
  foot(s, "XQuant-CL [3] predicts across layers; Looped Latent Attention [4] shares the cache across loops.");

  };
  F.m4 = () => {
  const p9 = J("ouro1.4b", "exp9_bits"), WT = "weighted, 4 layer groups";
  const hand = p9.rows.find((r) => r.name === "hand-made" && r.pattern.join() === "4,3,3,2"), plan = p9.rows.find((r) => r.name === WT && r.pattern.join() === "4,3,3,2");
  s = add("TITLE_ONLY", "Method", "Method 4 (ours): weight the errors, then set the bits", "This is our own small addition. In method 3 the number of bits per loop is a pattern we guessed, for example 4, 3, 3, 2, and it is the same for every layer and for keys and values. We replace the guess in three steps, all on a little training text. First, we compute the error of any choice without running the model. The error left after loop t is kappa times what has to be stored, which is the part alpha cannot predict plus the error handed over from the previous loop. Second, we measure a weight for each error. We disturb the keys or values of one loop in a quarter of the layers and see how far the output distribution moves. Rounding noise and storing nothing are measured separately, because storing nothing makes a systematic error, which can hurt more. Third, we search the bit sequences and take the smallest weighted error for the budget. As a safety check we compare this plan with the one from equal weights and with the pattern on held-out training text, and keep the best. Weighted bit allocation is classic in video coding. What is new here, as far as we checked, is to use it for cache differences between loops with measured weights.");
  const st = [["Compute the error of any choice of bits", [{ text: "E", options: { bold: true } }, { text: "t", options: { subscript: true, bold: true } }, { text: "  =  κ(bits)  ×  ( R", options: { bold: true } }, { text: "t", options: { subscript: true, bold: true } }, { text: "  +  α² E", options: { bold: true } }, { text: "t−1", options: { subscript: true, bold: true } }, { text: " )", options: { bold: true, breakLine: true } }, { text: "R: what the prediction misses. κ: share left after rounding.", options: { fontSize: 14 } }]],
    ["Measure how much each error matters", "Disturb the keys or values of one loop in a quarter of the layers. The weight w is how far the output moves."],
    ["Pick the bits with the smallest weighted error", "For each layer, loop, and K or V, at the same budget. Then keep the plan only if it beats the pattern on held-out training text."]];
  st.forEach(([h, d], i) => {
    const y = 1.6 + i * 1.5;
    s.addText(String(i + 1), { x: 0.6, y: y + 0.05, w: 0.6, h: 0.6, shape: S.ellipse, fill: { color: C.accent1 }, color: C.background1, bold: true, fontSize: 20, align: "center", valign: "middle", margin: 0, objectName: `Step ${i + 1}` });
    T(s, h, 1.4, y, 5.0, 0.4, { bold: true, fontSize: 18, color: C.accent1 });
    T(s, d, 1.4, y + 0.42, 4.9, 0.95, { fontSize: i === 0 ? 20 : 16 });
  });
  panel(s, 6.7, 1.55, 6.05, 4.35, "Plan panel");
  T(s, `Result for Ouro-1.4B at ${hand.budget.toFixed(1)} bits per value`, 7.0, 1.75, 5.5, 0.4, { bold: true, fontSize: 18 });
  const tint = (v) => (v < 0.5 ? "FFFFFF" : v < 2.5 ? "E3EEFB" : v < 3.6 ? "BBD5F4" : v < 4.5 ? "7FB0E8" : "2F6FBF"), nb = [{ type: "none" }, { type: "none" }, { type: "none" }, { type: "none" }];
  const rw = (n, v, b) => [cell(n, { bold: b, border: nb }), ...v.map((z) => cell(z.toFixed(1), { align: "center", fontSize: 16, bold: b, fill: { color: tint(z) }, color: z >= 4.5 ? C.background1 : C.text1 }))];
  s.addTable([[head("Bits"), ...[1, 2, 3, 4].map((t) => head(`loop ${t}`, M))], rw("Hand-made: all", hand.pattern, false), rw("Weighted: keys", plan.mean_bits.k, true), rw("Weighted: values", plan.mean_bits.v, true)],
    { x: 7.0, y: 2.3, w: 5.45, colW: [2.05, 0.85, 0.85, 0.85, 0.85], rowH: [0.42, 0.52, 0.52, 0.52], objectName: "Weighted plan" });
  T(s, [{ text: "Loop 1 is the base of every later prediction, so it gets more bits.", options: { breakLine: true, paraSpaceAfter: 6 } }, { text: "The last loop's keys are easy to predict, so many layers store nothing there." }], 7.0, 4.45, 5.45, 1.3, { fontSize: 16 });
  T(s, [{ text: "Same budget, no extra cost at run time. ", options: { bold: true, color: C.accent1 } }, { text: "The plan is computed once and stored with the model." }], 0.6, 6.1, 12.1, 0.5, { fontSize: 17 });
  foot(s, "Averages over layers; scale factors count in the budget. LoopQuant [10] and RAMP [2] set precision per loop; we set it per layer, loop, and K/V for cache differences.");
  };
  return F;
};
