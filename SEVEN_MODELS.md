# Seven-model evaluation

The starting point was commit `5720868` on `loopquant-five-models`. The original five-model experiments remain under `results/<model>`.

## Results and provenance

- [Combined tables](results/seven/tables.md) and [audit CSV](results/seven/audit.csv) cover 42 perplexities, 42 LAMBADA scores and 56 GSM8K scores. The audit lists the sample count for each score.
- Rows marked `archive` come from the original five models or [Thinking 1.4B](results/think14), which was evaluated in a separate run. Its directory includes the loop sensitivity grid and policy experiments. The seven-model extension covers the main evaluations only.
- Rows marked `new` come from [the final two Slurm jobs](results/seven). Files contain per-window NLLs, per-example hits or extracted numeric predictions. An empty revision means the source results did not record a revision. The new LoopedMoE 4-bit cache runs used IFM 500B. The earlier checkpoint version is unknown.
- Compare methods within rows. WikiText-2 uses 48 to 297 non-overlapping 1,024-position windows, depending on the original run. LAMBADA uses 500 or 1,000 examples. GSM8K uses the first 200 test examples with the original eight demonstrations, greedy decoding and up to 256 generated tokens. The R-Llama BF16 baseline was 5/200, which limits conclusions about accuracy retention.
- These are simulated quantization results. Reported cache bits cover the recurrent core and include scale overhead. They do not measure peak GPU memory or speed.

### Offline checks

Run these commands from the repository root with Python 3.11. They require no model weights.

```bash
python experiments/verify_seven.py
python experiments/seven_tables.py plan
python experiments/seven_tables.py report
```

The report rebuilds the two CSVs, audit and Markdown from JSON. Unset `LQ_SEVEN_OUT` to use the published snapshot. The original `experiments/tables.py` still generates the earlier report.

## Reproduce the two additional jobs

Run from a checkout under `/scratch/$USER` on a Slurm system with Conda, H200s, and network access for staging. The model loaders use the Hugging Face code at the revisions pinned in `hpc/prepare_seven.py`. Review the model code before use. Set `LQ_ACCOUNT` if the cluster requires a billing account. The original site-specific keeper is external. Set `KEEPER_SCRIPT` and `KEEPER_PY` to its paths to enable it.

```bash
bash hpc/setup.sh think26
bash hpc/seven.sh main
bash hpc/seven.sh gsm
bash hpc/seven.sh report
```

Each submission requests one H200 for up to 12 hours. The first runs Thinking 2.6B on WikiText-2 and LAMBADA. The second runs Thinking 2.6B, R-Llama, Huginn and LoopedMoE sequentially on GSM8K. They share calibration under a per-model file lock. The Slurm scripts write fresh results to ignored `runs/seven/` and reuse the archived scores. Repeat the submission after a timeout to resume. Model downloads and caches stay under scratch.

To reproduce the earlier Thinking 1.4B profiling and evaluation, use a separate scratch checkout, run `bash hpc/setup.sh think14`, then `bash hpc/submit.sh all think14`. This workflow writes into `results/think14/` and resumes existing rows. Start with that folder empty in the separate checkout to recompute everything.

## Code changes

- `loopquant/models.py` registers the Thinking checkpoints and adapts attention, positions and cache handling for the model families.
- `experiments/decode.py` extends the Exp5 decoding loop for Raven prelude and coda caches and padded batches. `experiments/gsm_prompt.py` extracts the original prompt and answer functions from `run_ouro_gsm8k.py`.
- `experiments/main7.py` runs the requested configurations. `experiments/plans.py` fits missing weighted cache plans using Exp9 and reuses recorded calibration when available.
- `experiments/exp10_grid.py`, `exp11_policy.py` and `report11.py` contain the additional profiling and policy analysis. Weight and KV quantizers remain in the original `loopquant/quant.py` and `loopquant/kv.py`.
