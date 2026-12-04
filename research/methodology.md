# AgentEnergy Lab - Methodology

## 1. Research objective
Quantify the computational (and, where possible, energy) cost of solving small data-processing tasks with (A) conventional Python, (B) a single local LLM call, (C) a LangGraph multi-agent workflow, and (D) an optimised agent, and determine when generating conventional software once is cheaper than invoking an agent repeatedly.

## 2. Research questions
See `research/research_questions.md` (RQ1-RQ7).

## 3. Experimental design
| Experiment | Question | Design |
|---|---|---|
| 1 Four-system comparison | RQ1-3, RQ7 | Same tasks through A-D, N trials each, order shuffled per trial (seeded). Optional ablation: D with each optimisation disabled. |
| 2 Break-even | RQ5-6 | Agent per-run cost from real agent trials. Software cost = one-time LLM code generation (+ failed attempts + validation) plus measured per-call execution of the validated code (batched). Cumulative curves for n in {1,5,10,25,50,100,500,1000}. |
| 3 Model comparison | RQ4 | System B across configured models, strictly one model at a time. Only Qwen 2.5 3B is configured. Groq optional, disabled. |
| 4 Caching | RQ2 | Identical requests repeated; agent with vs without cache, all other settings equal. |

### Variables
- **Independent:** system (A-D, ablations); number of trials/repetitions; max retries; optimisation toggles; model; repetition count n (Exp. 2); cache on/off (Exp. 4).
- **Dependent:** task success, quality score (0-1), wall time, CPU time, CPU utilisation, RAM peaks, tokens, LLM calls, agent steps, retries, failed attempts, cache hits, energy value + energy type, LLM runtime timings (load / prompt eval / generation).
- **Controlled:** benchmark file (SHA-256 stored), prompts (versioned + hashed), temperature 0 and fixed seed, context size, output-token cap, one model resident, `keep_alive`, warm-up call, hardware/OS, Python & package versions (stored per experiment). The user should additionally control: AC power, Windows power mode, no other heavy apps, no Streamlit during runs.

## 4. Benchmark task selection
13 tasks in 8 categories (extraction, validation, classification, text-to-JSON, report, summarisation) with easy/medium/hard labels. All but one are deterministically solvable; T13 (free-text summary) is deliberately *not*, so System A fails it and is recorded as a failure (`unsupported_task`), not hidden. Tasks are small enough for a 3B model on 8 GB RAM. Each task has an output JSON schema, expected output or rules, and (for deterministic tasks) separate `validation_examples` used only to validate generated code in Experiment 2, keeping the evaluation input out of the generation loop.

**Caveat:** System A's solvers were hand-written for these formats; their writing effort is not counted. They are more brittle than the "generalises" impression a 100% success rate may give.

## 5. Evaluation methodology
No LLM judge is used (it would add model calls/energy). `field_match` compares each expected field after normalisation (case, whitespace, trailing period, digits-only phones; numeric tolerance; list multiset). `rules` (T12 report, T13 summary) check numeric correctness, required content and length. Success = quality 1.0 AND schema-valid output; quality is the fraction of fields/rules satisfied. **Exact matching is unsuitable for free text**; rule checks are proxies - a summary can satisfy all rules yet be a poor summary. Generated JSON is always parsed and schema-validated; invalid JSON counts as failure (retried only in C/D, within bounds).
The reviewer agent never sees expected answers. Evaluation happens outside the measurement window.

## 6. Measurement methodology
- **Time:** `perf_counter` around the system run. Ollama-reported total/load/prompt/generation durations are stored separately.
- **CPU:** exact CPU seconds (delta of `cpu_times`) for the Python process plus processes whose name contains "ollama" (where inference runs). System-wide CPU% is sampled (noisy for runs < ~0.5 s); CPU utilisation derived from CPU time is also stored.
- **RAM:** peak resident memory of Python, of Ollama processes, and peak whole-system used RAM.
- **Tokens:** `exact`/runtime-reported when Ollama returns `prompt_eval_count`/`eval_count`; otherwise a 4-chars-per-token estimate labelled `estimated`; `mixed` if both occur. (Ollama can under-report prompt tokens when its prompt cache is reused.)
- **Energy** is labelled per trial:
  1. *directly measured* - RAPL (Linux) or NVML (NVIDIA). Component energy, not wall-socket. Not available on this Windows laptop without extra drivers; not used.
  2. *software-estimated* - CodeCarbon in offline mode (its own internal power model), and a transparent `TDP x CPU-time / logical cores` model (default TDP 15 W). Both are models, not electricity measurements, and exclude display, SSD, Wi-Fi, RAM (TDP model) and idle baseline.
  3. *unavailable* - stored as NULL, never replaced by a guess.
  The primary value is the first available estimate in `measurement.energy.estimate_priority`; all backend readings are kept in `energy_details_json`. Comparing energy across different types or different machines is invalid.
- **Idle baseline:** system CPU/RAM measured for a few seconds at the start of each experiment.
- **Groq (optional):** laptop measurements cover only the HTTP client; tokens/timings are provider-reported; provider GPU energy is unavailable and must not be claimed.

## 7. Repeated trials and statistics
Default 3 trials. Reported: mean, median, sample standard deviation, min, max, t-based 95% CI of the mean (n >= 2), Wilson 95% CI for success rates, ratios against a baseline. **No significance tests are computed**; with few trials all comparisons are exploratory. Dashboard labels groups with n < 10 as "exploratory only". Failed trials are stored.

## 8. Break-even calculation
For each task and metric (time, energy estimate, model calls, tokens):
`agent(n) = n * a`, `software(n) = g + n * s` where `a` = mean measured agent cost per run, `g` = measured one-time generation cost (all attempts, incl. failures), `s` = measured per-call cost of the validated generated function (batch cost / batch size).
Break-even (tested) = smallest tested n with `software(n) < agent(n)` (strict). Analytic crossover `g / (a - s)` is reported separately and flagged as extrapolation if beyond the tested range. Statuses: `break_even_in_range`, `no_break_even_in_range`, `never` (s >= a), `unavailable` (a needed measurement is missing), `generation_failed`. Curves are linear extrapolations of measured means (caching or cold-start effects of the agent are not modelled; see Exp. 4). Successful completions are expected values (n x success rate), not measured counts.
Generated code is screened (AST allow-list), validated in a subprocess with timeout on the validation examples, then timed in-process. Subprocess CPU time is not attributed to the measurement window (wall time is).

## 9. Threats to validity
Small benchmark (13 tasks) and small trial count; one small model; non-determinism of LLM inference despite temperature 0; thermal throttling and OS background activity on a laptop; 8 GB RAM may cause swapping; energy values are estimates; TDP is a nominal parameter; hand-written solvers biased toward the benchmark; reviewer quality of a 3B model is poor and affects C/D; rule-based scoring of free text; linear extrapolation in Exp. 2; code-gen validated on only 2 examples per task (generated code may still be wrong on other inputs - success on the actual task is recorded separately); prompts not tuned per system.

## 10. Reproducibility
Stored per experiment: UTC timestamps, full config + settings, hardware info, software versions, Ollama server version, model name and digest (when available), prompt version + hash, dataset SHA-256, seed, energy backend status, idle baseline, warm-up result. Raw trials go to SQLite (`results/agentenergy.db`) and one CSV per experiment (`results/raw/<id>_trials.csv`, never overwritten). Derived tables (break-even curves/summaries) are stored separately. `python -m experiments.runner export` writes the complete dataset. Logs are in `logs/`.

## 11. Future extensions
A second small local model (RQ4); an external USB/wall power meter for whole-laptop energy; Linux + RAPL runs; larger benchmark and more trials with proper statistical tests; non-linear agent cost (cache, batching); human or rubric validation of free-text quality; Groq/other providers with clearly separated client-side vs provider-side accounting.
