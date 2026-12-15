// Limits, take-aways and references.
module.exports = ({ K }) => {
  const { pres, C, S, add, T, badge } = K;
  K.section("Wrap-up");
  let s = add("TITLE_ONLY", "Wrap-up", "What did not work, and what we did not test", "These are the limits I would raise myself. The left side lists what failed. The numbers are simulated quantization, so there is no speed measurement. Calibration text and test text both come from WikiText-2, which favours the calibrated rows on perplexity. LAMBADA and GSM8K are the checks outside that domain.");
  const col = (t, x, color, items) => {
    s.addShape(S.roundRect, { x, y: 1.55, w: 5.9, h: 5.15, rectRadius: 0.05, fill: { color: C.background2 }, line: { type: "none" }, objectName: t });
    T(s, t, x + 0.3, 1.75, 5.3, 0.45, { bold: true, fontSize: 20, color });
    T(s, items.flatMap(([h, d], i) => [{ text: h, options: { bold: true, breakLine: true } }, { text: d, options: { breakLine: i < items.length - 1, paraSpaceAfter: 12 } }]), x + 0.3, 2.35, 5.3, 4.2, { fontSize: 16 });
  };
  col("Did not work", 0.6, C.accent2, [["Predicting the error and subtracting it", "About 97% of the error is left, with no gain in perplexity or GSM8K."], ["Weighting by the loss gradient", "Worse cache bits. In calibration, no gain outside perplexity."], ["Predicting from two or three earlier loops", "No better than from one, so we kept the simple predictor."], ["One plan for all models", "No single weighting wins everywhere, so the plan has to be picked on held-out text."]]);
  col("Not tested or limited", 6.85, C.accent1, [["No speed numbers", "Quantization is simulated; there is no low-bit kernel."], ["Calibration and test share a domain", "Both come from WikiText-2, from different splits. LAMBADA and GSM8K are outside it."], ["Choices made on test windows", "The hand-made cache settings of the combined table. Measured weights and the pick step were added after weak test results, using training text only."], ["Small samples", "GSM8K uses 200 problems per model, on three of the five models."]]);

  s = add("DARK_LIST", "Wrap-up", "Takeaways", "Four things to remember. Calibrate on every loop, because the weights see all of them. Second, look at how the model uses its loops. If it forgets errors, spend weight bits late. If its state settles, store almost nothing in the later caches. These are two different properties: LoopedMoE has the first and not the second. Third, let the error set the bits, and check the plan on held-out text before using it. The gain is largest when bits are few. Fourth, check a reasoning task. The 3-bit cache looked fine on perplexity and lost 15 points on GSM8K with Ouro 1.4B. A natural next step is a real low-bit kernel to measure speed.");
  [["Calibrate on every loop", "It removes 39–68% of the 4-bit loss in all five models, at no cost at run time."],
    ["See how the model uses its loops", "Errors fade: spend weight bits late. The state settles: store almost nothing in later caches."],
    ["Let the error set the bits, then check the plan", "At least as good as the hand-made pattern in 22 of 24 tests, with the largest gains at few bits."],
    ["Check a reasoning task, not only perplexity", "Ouro-1.4B with a 3-bit cache matched plain W4 in perplexity, but was 10 points worse on GSM8K."]].forEach(([h, d], i) => {
    const y = 1.75 + i * 1.3;
    badge(s, i + 1, 0.8, y + 0.05, C.accent1);
    T(s, [{ text: h, options: { bold: true, fontSize: 22, color: C.background1, breakLine: true, paraSpaceAfter: 3 } }, { text: d, options: { fontSize: 17, color: C.accent6 } }], 1.75, y, 10.8, 1.15);
  });

  s = add("TITLE_ONLY", "Wrap-up", "References", "The first four are the sources of the three techniques. The others are the models, the base quantizer, and related work on looped quantization.");
  const ref = (n, t, id) => [{ text: `[${n}]  `, options: {} }, { text: `arXiv:${id}`, options: { hyperlink: { url: `https://arxiv.org/abs/${id}` } } }, { text: `  ${t}`, options: { breakLine: true, paraSpaceAfter: 7 } }];
  T(s, "Techniques used", 0.6, 1.5, 5.8, 0.4, { bold: true, fontSize: 18, color: C.accent1 });
  T(s, [...ref(1, "Quantizing Looped Transformers: Feedback Exposure and Calibration Blindness", "2609.30820"), ...ref(2, "RAMP: Recurrent Adaptive Mixed Precision for Efficient Prefill in Recurrent-Depth Language Models", "2610.13041"),
    ...ref(3, "XQuant: Breaking the Memory Wall for LLM Inference with KV Cache Rematerialization", "2508.10395"), ...ref(4, "Looped Latent Attention: Cross-Loop KV Compression for Looped Transformers", "2607.15456"), ...ref(5, "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", "2210.17323")], 0.6, 2.0, 5.8, 4.7, { fontSize: 14 });
  T(s, "Models and related work", 6.9, 1.5, 5.8, 0.4, { bold: true, fontSize: 18, color: C.accent1 });
  T(s, [...ref(6, "Ouro: Scaling Latent Reasoning via Looped Language Models", "2510.25741"), ...ref(7, "Huginn: Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach", "2502.05171"), ...ref(8, "R-Llama: Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence", "2511.07384"),
    ...ref(9, "LoopQ: Quantization for Looped Language Models", "2605.16343"), ...ref(10, "LoopQuant: Accurate and Efficient Post-Training Quantization for Looped Transformers", "2610.16368"), ...ref(11, "Loopy: Low-Bit Quantization Framework for Looped Language Models", "2610.05265"), ...ref(12, "GuidedQuant: Large Language Model Quantization via Exploiting End Loss Guidance", "2505.07004"), ...ref(13, "Towards Looped Models Done Right, Part I: Topology, Input Injection, Recurrent-State Design", "2610.23036")], 6.9, 2.0, 5.85, 4.8, { fontSize: 14 });
};
