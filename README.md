# SVF Metaheuristic Design

Benchmark of eight metaheuristics that pick standard E-series resistors and capacitors
for a state-variable filter (SVF), followed by statistical and tolerance analysis.

## Problem

Choose R1..R6 (kOhm) and C1, C2 (nF) from the E12, E24 or E96 series (three decades) so that

    w0 = sqrt( (R4/R3) / (C1*C2*R5*R6) )
    Q  = R3*(R1+R2) / (R1*(R3+R4)) * sqrt( (R4*R5*C1) / (R3*R6*C2) )

match the targets. The objective (total design error) is

    f = 0.5*|w0 - w_target|/w_target + 0.5*|Q - 0.707|/0.707

## Algorithms

| Key | Algorithm | Notes |
|-----|-----------|-------|
| DE  | Differential Evolution (best/1/bin) | F and CR follow a schedule over the budget |
| GA  | Genetic Algorithm | tournament, uniform crossover, elitism |
| PSO | Particle Swarm Optimization | decreasing inertia |
| GWO | Grey Wolf Optimizer | |
| ABC | Artificial Bee Colony | NF = population size |
| HS  | Harmony Search | shrinking bandwidth |
| VS  | Vortex Search | starts from the best initial individual |
| TS  | Tabu Search | restarts from the 10 best initial individuals |

## Experimental protocol

- 91 targets (w0 = 5000 to 50000 rad/s), 3 series, 10 runs per case: 21,840 runs
- 50,000 objective evaluations per run for every algorithm (verified by assertion)
- Identical initial population per seed, independent random stream per algorithm
- Rankings and pairwise Wilcoxon signed-rank tests (Holm correction) on per-target median errors
- Monte Carlo yield (10,000 samples) of each algorithm's best design per series,
  with tolerances E12 10 %, E24 5 %, E96 1 % and spec w0 +/-5 %, Q +/-10 %

## Usage

    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

    python run_experiment.py --quick --runs 2 --max-evals 2000   # smoke test
    python run_experiment.py                                     # full benchmark

The full benchmark is about 1.09 billion objective evaluations and is computationally heavy.
Outputs go to `results/`: PNG figures in `figs/` and an Excel report.

## Tests

    pip install -r requirements-dev.txt
    python -m pytest

## Layout

    run_experiment.py     command-line entry point
    svf_opt/config.py     settings
    svf_opt/eseries.py    E12 / E24 / E96 values
    svf_opt/model.py      filter equations
    svf_opt/evaluator.py  budget-counting objective
    svf_opt/algorithms.py the eight optimizers
    svf_opt/experiment.py single-run worker
    svf_opt/statistics.py rankings and Wilcoxon tests
    svf_opt/montecarlo.py tolerance analysis
    svf_opt/plotting.py   figures

## Limitations

- Algorithm parameters were not tuned with an equal, documented effort. DE, ABC, VS and TS
  received specific modifications, so compare rankings with this in mind.
- The Monte Carlo analysis covers one design per algorithm and series, possibly at different
  target frequencies, so yields are not a like-for-like comparison of algorithms.
- Component models are ideal apart from tolerance (no op-amp or parasitic effects).

## License

MIT
