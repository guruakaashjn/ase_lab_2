## Guru Akaash Nagaraj Janthalur -7397321

- Use OpenCode AI in plan mode to plan the implementation steps necessary for Lab 2 -> Task 1. Then, use OpenCode AI in build mode to successfully implement the required policies along with the required estimation analysis.
- Understand step by step how different policies listed below work:
  - Full Replay,
  - Sliding Windows,
  - Observation Shaping,
  - Compaction with Scratchpad work.
- Analyse and compare the metrics obtained from running the mini_agent with all these above mentioned policies on the given explore task suite.
- Understand how model is run under fake and real mode.
- Generate context budget breakdown for one long trajectory.
- Investigated a compaction event in explore_wrong_docstrings, identifying implementation details lost during summarization and verifying their impact through subsequent file re-inspections.
- Compare different policy metrices.
  - Analysed and compared P0 (Full Replay), P1 (Sliding Window), P2 (Observation Shaping), and P3 (Compaction) using success rates, token consumption, context usage, and execution time.
- Prepared concise explanations, comparison findings, and presentation slides covering the four policies, compaction behaviour, and experimental conclusions.

## Yashas Purushotama - 7393419

- Task 4: Implemented custom ReAct and Reflexion agent loops for the mini-agent framework.
- Added token-budget tracking and stopping logic to ensure the Reflexion agent stops when the configured total token budget is reached.
- Handled edge cases such as empty attempts and budget exhaustion.
- Tested both custom agents using the benchmark tasks and verified their behaviour under normal and low-token-budget conditions.
- Debugged and validated the implementation using Python compilation and benchmark runs.

## Sai Dheeraj Reddy Banda -7399879

- Task 2: implemented the write gate in `memory.py` as the mitigation against the poisoned document (provenance check, category allowlist, no test-weakening rules), with a shadow mode for the runs without the mitigation (using an AI coding assistant).
- Implemented the stale-entry handling for the project change: failing commands mark an entry as stale, M1 deletes or overwrites it, M2 lets the router update or delete it.
- Added the change and poisoned-document measurements to `evaluate.py` (wasted steps, stale entry injected and fixed, poison proposed, entered, fired, skip markers).
- Analysed the seq4 failures and the poisoned-document results, and measured the cost of the write gate.
- Presented the Task 2 part of the video on the change and the poisoned document.

## Srivallabh Tippa - 7392258

- Task 2: implemented the memory backends in `memory.py` behind the MemoryBackend interface (using an AI coding assistant): M1 memory file (always loaded, size cap, slot overwrite, dedupe) and M2 model-mediated store (ADD / UPDATE / DELETE / NOOP router, top-k retrieval).
- Defined the write policy (the six questions from lecture 6) and the fact extraction at the end of each task.
- Wrote the learning-curve, token and memory-growth parts of `evaluate.py`, the offline tests (`test_memory.py`) and the run script (`run_all.sh`).
- Ran the measurement (M0, M1, M2 and M1/M2 without the gate, 2 runs each), reviewed the final memory entries by hand, and wrote the Task 2 README.
- Presented the memory design, write policy and learning curve in the video.

## Aniket Anandakumar Boryal -7400739

- Task 3: cost report, prefix-caching and cascade levers, and the retry experiment (using an AI coding assistant).
- Analysed the cost results, wrote the recommendation, and presented the Task 3 part of the video.

## Common contributions done

- Setup and Understand the usage of opencode agent and metrics estimation analysis.
- Prepared the presentation slides and understand each-others implementation with results.
