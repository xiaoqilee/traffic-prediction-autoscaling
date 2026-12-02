# Traffic Prediction and Autoscaling

This project uses Azure Functions invocation traces to study whether more accurate traffic forecasts improve autoscaling at comparable server cost. It compares forecast-driven and reactive scaling on request latency, service-level objective (SLO) violations, and server-minutes.

## How to Run

Each part's README contains its run commands and instructions on where to execute them.

- **Part 1 — Traffic forecasting.** Prepare the Azure Functions workloads, train forecasting models, and export predictions. [Part 1 README](part1/README.md#run)
- **Part 2 — Autoscaling simulation.** Replay workloads with forecast-driven and reactive scaling policies. [Part 2 README](part2/README.md#running-the-example)
- **Part 3 — Evaluation.** Analyze forecast accuracy and compare service quality at matched server-minute budgets. [Part 3 README](part3/README.md#running)

The project uses a shared `uv` virtual environment at `.venv/` in the repository root. The Part 1 README includes environment setup commands.
