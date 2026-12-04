# AgentEnergy Lab

**A reproducible research prototype for measuring when an AI agent is worth its energy.**

> *When should we use an AI agent to solve a task, and when is conventional deterministic software a more energy-efficient and reliable solution?*

AgentEnergy Lab runs the same benchmark tasks through four approaches, records time, CPU/RAM, tokens, LLM calls and energy (always labelled **measured / estimated / unavailable**), and computes when one-time AI-generated software beats repeatedly calling an agent. It is built for a CPU-only laptop (8 GB RAM) with a local model served by [Ollama](https://ollama.com).

**Status:** working research prototype with a small pilot dataset. Results below are **exploratory** (very few trials), not statistically established.

---

## The four systems

| System | Description |
|---|---|
| **A – Traditional Python** | Hand-written deterministic solvers, no LLM |
| **B – Single LLM** | One `qwen2.5:3b` call per task (via Ollama), JSON output |
| **C – Multi-agent (LangGraph)** | Planner → Executor → Reviewer with a configurable retry bound |
| **D – Optimised agent** | C plus switchable optimisations: deterministic routing, response cache, plan reuse, deterministic-only review, retry limit, model routing |

## The four experiments

1. **System comparison** – A–D on the same tasks, repeated trials (optional ablation: D with each optimisation disabled).
2. **Break-even** – an agent invoked every time vs. LLM-generated Python validated once and executed repeatedly; break-even for time, energy estimate, model calls and tokens (repetitions 1 to 1000).
3. **Model comparison** – provider-independent adapter (Ollama; optional Groq, disabled by default).
4. **Caching** – identical repeated requests with vs. without a cache.

A Streamlit dashboard shows overview, system comparison, break-even, agent efficiency, experiment history and methodology. It displays only real recorded results (empty states otherwise).

## Honest energy measurement

Every energy value carries one of three labels:

- **measured** – hardware counters (Intel RAPL on Linux, NVIDIA NVML). Component energy, not wall-socket.
- **estimated** – CodeCarbon (offline mode) and a transparent `TDP x CPU-time` model. **Not** measured electricity.
- **unavailable** – stored as `NULL`, never guessed.

On Windows (the development machine) RAPL is not accessible, so **all energy values are estimates**. Both estimators are stored side by side because they disagree in absolute terms (CodeCarbon was about 2.5x the TDP model in the pilot); relative comparisons are consistent. Whole-laptop energy (display, SSD, Wi-Fi, idle baseline) is not captured. Details: [`research/methodology.md`](research/methodology.md).

---

## Quick start (Windows PowerShell 5.1, Python 3.11)

Requires Ollama running with the model already installed (`ollama list` shows `qwen2.5:3b`). The project never downloads models.

```powershell
git clone <your-repo-url> AgentEnergy-Lab
cd AgentEnergy-Lab
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m pip install --upgrade pip
pip install -r requirements.txt

python -m experiments.runner check          # Ollama, model, energy backends, benchmark
python -m pytest tests -q                   # 60 tests, scripted fake LLM (Ollama not needed)
```

### Run experiments

```powershell
# small first run
python -m experiments.runner comparison --trials 1 --limit-tasks 3 --systems A_traditional,B_single_llm

# Experiment 1 (default 3 trials; hours on a CPU laptop)
python -m experiments.runner comparison
python -m experiments.runner comparison --ablation

# Experiment 2
python -m experiments.runner break-even --tasks T08 --agent-trials 2

# Experiments 3 and 4
python -m experiments.runner model-comparison --trials 2
python -m experiments.runner caching --repeats 3 --tasks T01,T05

# dashboard (do not run during experiments) and export
streamlit run app.py
python -m experiments.runner export
```

**For cleaner measurements:** plug in AC power, keep the same Windows power mode, close other applications (RAM is tight on 8 GB), and do not use the laptop during a run.

Configuration lives in `config/settings.yaml` (model, timeouts, energy backends, TDP) and `config/experiment_config.yaml` (trials, retries, optimisation toggles, break-even tasks). Optional Groq: set `llm.groq.enabled: true` and `GROQ_API_KEY` in `.env` (copy `.env.example`). It is not needed for anything else.

---

## Pilot results (exploratory)

Environment: ASUS VivoBook X421EA, Intel Core i5-1135G7, 7.7 GB RAM, Windows, CPU-only, Ollama `qwen2.5:3b` (digest `357c53fb659c`), temperature 0. Energy = CodeCarbon estimate. Experiment IDs and raw CSVs are in `results/raw/`.

> Caveats: one trial per cell in Experiment 1 (A/B and C/D were run in separate sessions, on battery power), two agent trials in Experiment 2. At temperature 0 repeated trials produce identical token counts, so they are not independent samples. The machine was already near its RAM limit (about 7.2 GB used) before the LLM started.

### Experiment 1: three structured tasks, one trial

| Task | System | Success | Time (s) | LLM calls | Tokens | Energy, CodeCarbon (Wh) |
|---|---|:-:|--:|--:|--:|--:|
| T01 extract contact | A_traditional | yes | 0.002 | 0 | 0 | below resolution |
| | D_optimised | yes | 0.0005 | 0 | 0 | below resolution |
| | B_single_llm | yes | 34.4 | 1 | 201 | 0.172 |
| | C_multi_agent | yes | 152.5 | 3 | 611 | 0.760 |
| T02 noisy contact | B_single_llm | yes | 53.8 | 1 | 237 | 0.268 |
| | C_multi_agent | yes | 195.7 | 3 | 784 | 0.976 |
| T03 missing fields | B_single_llm | yes | 57.7 | 1 | 202 | 0.287 |
| | C_multi_agent | yes | **671.7** | **7** | **1,830** | **3.329** |

(A and D on T02/T03 were also correct with 0 LLM calls.)

Observations:

- **Multi-agent overhead was large and variable.** C cost 3.6x to 11.6x the estimated energy of a single LLM call for the same correct answers.
- **T03 hit the retry bound.** C made 7 calls (planner, 3 executor and 3 reviewer attempts); the reviewer's `approved` flag was false, yet the final answer was correct. The same 7-call pattern reproduced in both Experiment 2 agent trials. The working hypothesis is that the 3B reviewer rejects a correct output repeatedly; the reviewer's feedback text was not stored in this pilot, so this is not yet confirmed.
- **D routed all three deterministic tasks to Python** (0 LLM calls), matching A by construction. D's behaviour on tasks that need the LLM was not covered by this pilot.
- Sub-second runs (A, D) are below the sampling resolution of the energy estimators; their energy values are noise and should not be compared.

### Experiment 2: break-even (no break-even point obtained)

| Task | Agent every time (mean of 2 runs) | One-time generation (1 run) | Outcome |
|---|---|---|---|
| T08 text to order JSON | 189 s, 3 calls, 0.94 Wh | 476 s, 3 attempts, 2.37 Wh | **generation failed**: greedy regex failed validation on all attempts |
| T03 missing fields | 504 s, 7 calls, 2.51 Wh | 560 s, 2.77 Wh | **generation failed**: `ReadTimeout` from Ollama, system RAM at about 7.88 GB (consistent with memory saturation; paging was not measured) |

No break-even was computed, so RQ5 and RQ6 remain unanswered. These are documented negative results for a 3B model used as a code generator on this hardware. The failures are recorded, not hidden, and the generation cost is still reported.

---

## Reproducibility

Each experiment stores: UTC timestamps, full configuration, hardware and software versions, Ollama server version, model name and digest, prompt version and hash, dataset SHA-256, seed, energy-backend status, idle baseline and warm-up result. Raw trials go to SQLite (`results/agentenergy.db`, insert-only) and one CSV per experiment (never overwritten). Failed trials are never discarded. `python -m experiments.runner export` writes the complete dataset.

## Limitations

- Small benchmark (13 tasks), few trials, one small model; no significance tests are computed.
- Energy values are estimates; the TDP parameter (default 15 W) is nominal.
- System A's solvers are hand-written for the benchmark formats; authoring effort is not counted.
- Free-text quality (T13) is scored with rule checks, which are only a proxy.
- Break-even curves are linear extrapolations of measured per-run means.
- LLM-generated code is AST-screened and validated in a subprocess with a timeout, but this is **not** a hardened sandbox.

## Roadmap

- Store reviewer feedback and per-attempt outputs; option to skip CodeCarbon's slow hardware detection on loaded machines.
- Full 13-task runs with 3 or more trials; ablation of D's optimisations; caching and model-comparison experiments.
- Test a stronger model generating code once against a small local agent at runtime.
- Linux/RAPL or an external power meter to replace estimates with measurements.

## Project layout

```
app.py                  Streamlit dashboard entry point
benchmark/              tasks.json, loader, deterministic evaluator
providers/              Ollama and (optional) Groq adapters
systems/                A traditional, B single LLM, C multi-agent, D optimised
measurement/            resource monitor, energy monitor, token tracker, hardware info
experiments/            runner (CLI), comparison, break_even, caching, model_comparison, codegen
database/               SQLite schema and repository
analysis/               statistics and charts
dashboard/              six dashboard pages
research/               methodology, research questions, report template
tests/                  unit and end-to-end tests
config/                 settings.yaml, experiment_config.yaml
```
