# AgentEnergy Lab - Results Report (TEMPLATE)
> Fill every `<...>` from the dashboard / exported CSVs. Do not add claims the data does not support.

## 1. Setup
- Experiment IDs: <exp1 id>, <exp2 id>, <exp3 id>, <exp4 id>
- Date range: <...>  Hardware: <from experiment hardware_json>  Power: <AC/battery, power mode>
- Model: <name + digest>  Prompt version: <...>  Dataset SHA-256: <...>  Trials per cell: <N>
- Energy type(s) in use: <estimated / measured / unavailable>  (state backend + TDP setting)

## 2. Experiment 1 - system comparison
| System | Success % (95% CI) | Time s (mean ± sd) | CPU s | RAM MB | Energy (type) | Tokens (source) | LLM calls |
|---|---|---|---|---|---|---|---|
| A_traditional | <> | <> | <> | <> | <> | n/a | 0 |
| B_single_llm | <> | | | | | | |
| C_multi_agent | <> | | | | | | |
| D_optimised | <> | | | | | | |
Observations (descriptive; state n and that no significance test was run): <...>

## 3. Experiment 2 - break-even (per task)
| Task | Metric | Generation cost | Agent / run | Software / run | Break-even (tested) | Analytic crossover | Status |
|---|---|---|---|---|---|---|---|
Notes (extrapolation, generation failures, validation coverage): <...>

## 4. Experiment 3 - models: <models run / skipped>
## 5. Experiment 4 - caching: hit rate <>, calls saved <>, tokens saved <>, time saved <>, output correctness <>
## 6. Quality vs cost (RQ7): <...>
## 7. Limitations and threats to validity (adapt from research/methodology.md): <...>
## 8. Conclusions supported by the data: <only what the numbers support>
## 9. Next steps: <...>
