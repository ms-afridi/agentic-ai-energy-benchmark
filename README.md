# AgentEnergy Lab
Reproducible research prototype: **when is an AI agent worth its energy?** Compares conventional Python (A), a single local LLM (B), a LangGraph multi-agent workflow (C) and an optimised agent (D), plus break-even, model-comparison and caching experiments, with a Streamlit dashboard. Target: Windows PowerShell 5.1, Python 3.11, 8 GB RAM, CPU-only, Ollama + `qwen2.5:3b`.

Energy is always labelled **measured / estimated / unavailable**. On Windows the energy numbers are **estimates** (CodeCarbon + a TDP x CPU-time model), not measured electricity. See `research/methodology.md`.

## 1. Setup (PowerShell 5.1)
```powershell
# 1. Put the AgentEnergy-Lab folder where you like (unzip it), then:
cd $HOME\Documents\AgentEnergy-Lab

# 2. Create + activate a virtual environment (Python 3.11)
py -3.11 -m venv .venv          # or: python -m venv .venv
.\.venv\Scripts\Activate.ps1    # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 3. Install
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Check Ollama + model (no model is downloaded by this project)
Invoke-RestMethod http://localhost:11434/api/version
ollama list                      # must show qwen2.5:3b
python -m experiments.runner check
```
If Ollama is not running: start the Ollama app (or `ollama serve` in another window).

## 2. Run
```powershell
python -m pytest tests -q        # unit tests (use a scripted fake LLM; Ollama not needed)

# small initial experiment (3 tasks, 1 trial, systems A and B only)
python -m experiments.runner comparison --trials 1 --limit-tasks 3 --systems A_traditional,B_single_llm

# full Experiment 1 (all tasks, default 3 trials, systems A-D)
python -m experiments.runner comparison
python -m experiments.runner comparison --ablation        # also D with each optimisation disabled

# Experiment 2: generated software vs agent every time (tasks in config/experiment_config.yaml)
python -m experiments.runner break-even --tasks T08 --agent-trials 2
python -m experiments.runner break-even

# Experiment 3: model comparison (only qwen2.5:3b configured by default)
python -m experiments.runner model-comparison --trials 2

# Experiment 4: caching
python -m experiments.runner caching --repeats 3 --tasks T01,T05

# Dashboard (do not run during experiments - it uses CPU)
streamlit run app.py

# Export the complete raw dataset to results\processed\
python -m experiments.runner export
```
LLM calls on a CPU-only laptop are slow (expect many seconds per call; the multi-agent systems make several calls per task). Start with the small run above and scale up. Interrupting (Ctrl+C) keeps completed trials and marks the experiment `interrupted`.

**For cleaner measurements:** plug in AC power, fix the Windows power mode, close other apps, do not use the laptop during a run, run all experiments in the same conditions.

## 3. Configuration
- `config/settings.yaml` - model, Ollama host/timeouts, context size, energy backends, TDP, Groq (disabled), paths.
- `config/experiment_config.yaml` - trials, systems, retries, each optimisation toggle, break-even tasks/repetitions, caching tasks.
- Optional Groq: set `llm.groq.enabled: true` and `GROQ_API_KEY` in `.env` (copy `.env.example`); add `{provider: groq, ...}` under `model_comparison.models`. Not needed for anything else.

## 4. Outputs
- `results/agentenergy.db` (SQLite: `experiments`, `trials`, `break_even_curve`, `break_even_summary`), insert-only raw trials.
- `results/raw/<experiment_id>_trials.csv` (one per experiment, never overwritten), `results/processed/` exports, `logs/`.
- `research/report_template.md` for writing up *your* real results.

## 5. Layout
`benchmark/` tasks + loader + evaluator - `providers/` Ollama/Groq adapters - `systems/` A-D - `measurement/` resources, energy, tokens, hardware - `experiments/` runner and experiments (+ `codegen.py` for Exp. 2) - `database/` - `analysis/` stats + charts - `dashboard/` six pages - `tests/`.

## 6. Notes and limitations
- Generated code (Exp. 2) is AST-screened and validated in a subprocess with a timeout, but this is not a hardened sandbox.
- System A's solvers are hand-written for the benchmark formats; their authoring effort is not counted.
- Statistics are descriptive; with few trials nothing is statistically established.
