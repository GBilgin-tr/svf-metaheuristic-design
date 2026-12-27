"""Eight metaheuristics with a common signature: run(ev, rng, pop0, max_idx).

Each runs until the evaluator raises BudgetExhausted.
"""

from collections import deque

import numpy as np

from . import config


def run_de(ev, rng, pop0, max_idx):
    """DE/best/1/bin with progress-scheduled F (0.9->0.4, dithered) and CR (0.7->0.9)."""
    pop = pop0.copy()
    NP, D = pop.shape
    fit = np.array([ev(p) for p in pop])
    while True:
        progress = ev.progress
        F_base = 0.9 - 0.5 * progress
        F_range = 0.2
        CR = 0.7 + 0.2 * progress

        b = np.argmin(fit)
        for i in range(NP):
            r = rng.choice([k for k in range(NP) if k != i], 2, replace=False)
            F = F_base + rng.uniform(-F_range, F_range)
            mutant = pop[b] + F * (pop[r[0]] - pop[r[1]])
            cross = rng.random(D) < CR
            cross[rng.integers(D)] = True
            trial = np.clip(np.where(cross, mutant, pop[i]), 0, max_idx)
            f = ev(trial)
            if f <= fit[i]:
                pop[i], fit[i] = trial, f


def run_ga(ev, rng, pop0, max_idx):
    """Genetic algorithm: tournament selection, uniform crossover, 2 elites."""
    pop = pop0.copy()
    NP, D = pop.shape
    fit = np.array([ev(p) for p in pop])

    def tournament():
        t = rng.choice(NP, 4, replace=False)
        return pop[t[np.argmin(fit[t])]]

    while True:
        mr = 0.20 * (1.0 - 0.8 * ev.progress)
        order = np.argsort(fit)
        new_pop = [pop[order[0]].copy(), pop[order[1]].copy()]
        new_fit = [fit[order[0]], fit[order[1]]]
        for _ in range(NP - 2):
            p1, p2 = tournament(), tournament()
            child = np.where(rng.random(D) < 0.5, p1, p2)
            m = rng.random(D) < mr
            child = np.clip(child + m * rng.normal(0, 1.5, D), 0, max_idx)
            new_pop.append(child)
            new_fit.append(ev(child))
        pop, fit = np.array(new_pop), np.array(new_fit)


def run_pso(ev, rng, pop0, max_idx):
    """Global-best PSO with linearly decreasing inertia."""
    X = pop0.copy()
    NP, D = X.shape
    V = rng.uniform(-0.5, 0.5, (NP, D))
    pbest, pfit = X.copy(), np.full(NP, np.inf)
    gbest, gfit = X[0].copy(), np.inf
    c1 = c2 = 1.8
    while True:
        w = 0.9 - 0.6 * ev.progress
        for i in range(NP):
            f = ev(X[i])
            if f < pfit[i]:
                pfit[i], pbest[i] = f, X[i].copy()
                if f < gfit:
                    gfit, gbest = f, X[i].copy()
        r1, r2 = rng.random((NP, D)), rng.random((NP, D))
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        V = np.clip(V, -0.1 * max_idx, 0.1 * max_idx)
        X = np.clip(X + V, 0, max_idx)


def run_gwo(ev, rng, pop0, max_idx):
    """Grey Wolf Optimizer."""
    W = pop0.copy()
    NP, D = W.shape
    sc = {"a": np.inf, "b": np.inf, "d": np.inf}
    pos = {"a": np.zeros(D), "b": np.zeros(D), "d": np.zeros(D)}
    while True:
        for i in range(NP):
            s = ev(W[i])
            if s < sc["a"]:
                sc["d"], pos["d"] = sc["b"], pos["b"].copy()
                sc["b"], pos["b"] = sc["a"], pos["a"].copy()
                sc["a"], pos["a"] = s, W[i].copy()
            elif s < sc["b"]:
                sc["d"], pos["d"] = sc["b"], pos["b"].copy()
                sc["b"], pos["b"] = s, W[i].copy()
            elif s < sc["d"]:
                sc["d"], pos["d"] = s, W[i].copy()
        a = 2.0 * (1.0 - ev.progress)

        def pull(leader):
            A = 2 * a * rng.random((NP, D)) - a
            C = 2 * rng.random((NP, D))
            return leader - A * np.abs(C * leader - W)

        W = np.clip((pull(pos["a"]) + pull(pos["b"]) + pull(pos["d"])) / 3.0, 0, max_idx)


def run_abc(ev, rng, pop0, max_idx):
    """Artificial Bee Colony using the whole population as food sources."""
    foods = np.round(pop0).astype(float)
    NF, D = foods.shape
    fit = np.array([ev(f) for f in foods])
    trials = np.zeros(NF)
    limit = NF * D // 2

    def try_update(i):
        k = rng.choice([x for x in range(NF) if x != i])
        j = rng.integers(D)
        v = foods[i].copy()
        step = rng.uniform(-1, 1) * (foods[i][j] - foods[k][j])
        new = int(np.clip(np.round(foods[i][j] + step), 0, max_idx))
        if new == v[j]:
            new = int(np.clip(v[j] + rng.choice([-1, 1]), 0, max_idx))
        v[j] = new
        f = ev(v)
        if f < fit[i]:
            foods[i], fit[i], trials[i] = v, f, 0
        else:
            trials[i] += 1

    while True:
        # Employed bees
        for i in range(NF):
            try_update(i)
        # Onlooker bees (rank-weighted selection)
        ranks = np.argsort(np.argsort(fit))
        p = (NF - ranks).astype(float)
        p /= p.sum()
        for _ in range(NF):
            try_update(rng.choice(NF, p=p))
        # Scout bees
        elite = np.argmin(fit)
        for i in range(NF):
            if trials[i] > limit and i != elite:
                foods[i] = rng.integers(0, max_idx + 1, size=D)
                fit[i] = ev(foods[i])
                trials[i] = 0


def run_hs(ev, rng, pop0, max_idx):
    """Harmony Search with shrinking pitch-adjustment bandwidth."""
    hm = np.round(pop0).astype(float)
    HMS, D = hm.shape
    fit = np.array([ev(h) for h in hm])
    hmcr, par = 0.95, 0.35
    while True:
        bw = max(1, int(round(0.10 * max_idx * (1.0 - ev.progress))))
        new = np.empty(D)
        for j in range(D):
            if rng.random() < hmcr:
                new[j] = hm[rng.integers(HMS), j]
                if rng.random() < par:
                    new[j] = np.clip(new[j] + rng.integers(-bw, bw + 1), 0, max_idx)
            else:
                new[j] = rng.integers(0, max_idx + 1)
        f = ev(new)
        worst = np.argmax(fit)
        if f < fit[worst]:
            hm[worst], fit[worst] = new, f


def run_vs(ev, rng, pop0, max_idx):
    """Vortex Search, centred initially on the best member of pop0."""
    pop_fits = np.array([ev(p) for p in pop0])
    best_i = np.argmin(pop_fits)
    mu = pop0[best_i].copy()
    best_f = pop_fits[best_i]
    D = pop0.shape[1]

    while True:
        radius = max((max_idx / 2.0) * (1.0 - ev.progress) ** 2.5, 1e-4)
        cands = np.clip(rng.normal(mu, radius, size=(config.POP_SIZE, D)), 0, max_idx)
        fs = np.array([ev(c) for c in cands])
        m = np.argmin(fs)
        if fs[m] < best_f:
            best_f, mu = fs[m], cands[m].copy()


def run_ts(ev, rng, pop0, max_idx, tenure=50):
    """Tabu Search with restarts from the 10 best members of pop0."""
    NP, D = pop0.shape
    pop_fits = np.array([ev(p) for p in pop0])
    order = np.argsort(pop_fits)
    cur = np.round(pop0[order[0]]).astype(int)
    best_f = pop_fits[order[0]]
    tabu = deque(maxlen=tenure)

    restart_pool = [np.round(pop0[i]).astype(int) for i in order[:min(10, NP)]]
    restart_idx = 1  # index 0 is already in use
    no_improve = 0
    restart_patience = 200  # iterations without improvement before a restart

    while True:
        max_step = max(1, int(round(0.15 * max_idx * (1.0 - ev.progress))))
        s = int(rng.integers(1, max_step + 1))
        cand, cand_f = None, np.inf
        for d in range(D):
            for step in {-1, 1, -s, s}:
                n = cur.copy()
                n[d] += step
                if n[d] < 0 or n[d] > max_idx:
                    continue
                f = ev(n)
                if tuple(n) in tabu and not f < best_f:
                    continue
                if f < cand_f:
                    cand, cand_f = n, f
        if cand is None:
            cand = rng.integers(0, max_idx + 1, size=D)
            cand_f = ev(cand)
        cur = cand
        tabu.append(tuple(cur))

        if cand_f < best_f:
            best_f = cand_f
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= restart_patience and restart_idx < len(restart_pool):
            cur = restart_pool[restart_idx].copy()
            restart_idx += 1
            tabu.clear()
            no_improve = 0


ALGORITHMS = {"DE": run_de, "GA": run_ga, "PSO": run_pso, "GWO": run_gwo,
              "ABC": run_abc, "HS": run_hs, "VS": run_vs, "TS": run_ts}
