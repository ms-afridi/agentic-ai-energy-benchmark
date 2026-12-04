**Central question:** When should we use an AI agent to solve a task, and when is conventional deterministic software a more energy-efficient and reliable solution?

| # | Research question | Where answered |
|---|---|---|
| RQ1 | How much computational effort does a task need when solved with an AI model (time, CPU time, RAM, tokens, energy estimate)? | Experiment 1 (B vs A) |
| RQ2 | How does the number of LLM calls affect total computational cost? | Experiment 1 (calls vs cost, per trial) |
| RQ3 | How much extra overhead does a multi-agent system add over a single call? | Experiment 1 (C vs B) |
| RQ4 | Does a smaller local model reduce energy consumption? | Experiment 3 (needs a 2nd installed model; only Qwen 2.5 3B is configured by default) |
| RQ5 | Can AI-generated conventional software become more efficient when a task repeats many times? | Experiment 2 |
| RQ6 | At how many repetitions does generated software beat repeatedly invoking the agent (time / energy estimate / model calls)? | Experiment 2 (break-even) |
| RQ7 | How do quality, success rate, time and cost relate? | Experiments 1-4 (per-trial quality + cost columns) |
