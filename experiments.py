
import json
import math
import os
import random
import sys
import time
import statistics as st
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import core
import view

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
RES = os.path.join(OUT, "results.json")
MAPS = list(core.MAPS.keys())
MAP_LABEL = {"hospital": "Hospital ward", "factory": "Factory floor", "office": "Office building"}
COL = {"static": "#9e9e9e", "replan": "#42a5f5", "risk_fixed": "#ff9800", "risk_learn": "#2e7d32"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load():
    return json.load(open(RES)) if os.path.exists(RES) else {}


def save(key, val):
    r = load()
    r[key] = val
    json.dump(r, open(RES, "w"), indent=1)


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else 0.0

# ------------------------------------------------------------------ E1
def e1():
    algos = ["bfs", "dijkstra", "greedy", "astar"]
    res = {}
    rnd = random.Random(11)
    for m in MAPS:
        acc = {a: {"exp": [], "ms": [], "ratio": []} for a in algos}
        for seed in range(1, 9):
            sim = core.make_sim(m, "risk_fixed", "field", seed=seed, ignition_mode="critical")
            for _ in range(15):
                sim.step()
            cost = sim.build_cost()
            starts = [c for c in sim.world.floor_cells if cost[c] != core.INF]
            for s in rnd.sample(starts, 25):
                ref = core.search(sim.world, s, cost, "dijkstra")
                if ref is None:
                    continue
                for a in algos:
                    t0 = time.perf_counter()
                    r = core.search(sim.world, s, cost, a)
                    dt = (time.perf_counter() - t0) * 1000
                    acc[a]["exp"].append(r["expanded"])
                    acc[a]["ms"].append(dt)
                    acc[a]["ratio"].append(r["cost"] / ref["cost"])
        res[m] = {a: {"expanded": float(np.mean(v["exp"])), "ms": float(np.mean(v["ms"])),
                      "ratio": float(np.mean(v["ratio"])),
                      "optimal_pct": 100.0 * float(np.mean([x <= 1 + 1e-9 for x in v["ratio"]])),
                      "queries": len(v["exp"])} for a, v in acc.items()}
    save("e1", res)
    names = {"bfs": "BFS", "dijkstra": "Dijkstra", "greedy": "Greedy", "astar": "A*"}
    colors = {"bfs": "#90a4ae", "dijkstra": "#42a5f5", "greedy": "#ef5350", "astar": "#2e7d32"}
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
    for ax, key, ttl, yl in zip(axs, ["expanded", "ms", "ratio"],
                                ["Nodes expanded per query", "Time per query", "Path cost / optimal cost"],
                                ["cells", "milliseconds", "ratio"]):
        for k, a in enumerate(algos):
            vals = [res[m][a][key] for m in MAPS]
            ax.bar(np.arange(3) + (k - 1.5) * 0.2, vals, 0.2, label=names[a], color=colors[a])
        ax.set_xticks(range(3))
        ax.set_xticklabels([MAP_LABEL[m].split()[0] for m in MAPS])
        ax.set_title(ttl, fontweight="bold")
        ax.set_ylabel(yl)
        ax.grid(axis="y", alpha=0.3)
        if key == "ratio":
            ax.axhline(1, color="k", lw=0.8)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_e1_search.png"), dpi=170)
    plt.close(fig)
    print("e1 done")

# ------------------------------------------------------------------ E2
def e2():
    Ns = [10, 25, 50, 100, 200, 400]
    modes = [("astar", 1, "A* for every person, every tick"), ("astar", 4, "A* for every person, every 4 ticks"),
             ("field", 1, "Shared flow field, every tick")]
    res = {}
    for planner, every, label in modes:
        vals = []
        for N in Ns:
            ms = []
            for seed in (1, 2, 3):
                sim = core.make_sim("factory", "risk_fixed", planner, seed=seed, n_agents=N,
                                    ignition_mode="critical", replan_every=every)
                for _ in range(12):
                    sim.step()
                ms.append(st.mean(sim.hist["plan_ms"]))
            vals.append(float(np.mean(ms)))
        res[label] = vals
    res["N"] = Ns
    save("e2", res)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    cl = ["#d32f2f", "#ff9800", "#2e7d32"]
    for (planner, every, label), c in zip(modes, cl):
        ax.plot(Ns, res[label], "o-", color=c, lw=2, label=label)
    ax.axhline(100, color="gray", ls="--", lw=1)
    ax.text(12, 115, "100 ms = 10 updates per second", color="gray", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(Ns)
    ax.set_xticklabels(Ns)
    ax.set_xlabel("Number of people")
    ax.set_ylabel("Planning time per tick (ms)")
    ax.set_title("Real-time scalability (factory floor)", fontweight="bold")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_e2_scalability.png"), dpi=170)
    plt.close(fig)
    print("e2 done")

# ------------------------------------------------------------------ E3
def e3():
    seeds = list(range(1, 101))
    res = {}
    for mode in ("random", "critical"):
        res[mode] = {}
        for m in MAPS:
            res[mode][m] = {}
            for strat in core.STRATEGIES:
                dead, tm = [], []
                for sd in seeds:
                    r = core.make_sim(m, strat, "field", seed=sd, ignition_mode=mode).run()
                    dead.append(r["dead_pct"])
                    tm.append(r["mean_time"])
                res[mode][m][strat] = {"dead": dead, "time": tm}
            print("e3", mode, m, flush=True)
    summ = {}
    for mode in res:
        summ[mode] = {}
        for m in MAPS:
            summ[mode][m] = {}
            base = np.array(res[mode][m]["replan"]["dead"])
            for strat in core.STRATEGIES:
                d = np.array(res[mode][m][strat]["dead"])
                t = np.array([x for x in res[mode][m][strat]["time"] if x == x])
                diff = d - base
                summ[mode][m][strat] = {"dead_mean": float(d.mean()), "dead_ci": ci95(d),
                                        "safe_mean": float(100 - d.mean()),
                                        "time_mean": float(t.mean()), "time_ci": ci95(t),
                                        "diff_vs_replan": float(diff.mean()), "diff_ci": ci95(diff)}
    save("e3", summ)
    json.dump(res, open(os.path.join(OUT, "e3_raw.json"), "w"))
    for key, fn, yl, ttl in (("dead", "fig_e3_casualties.png", "Casualties (% of people)", "Casualties per strategy"),
                              ("time", "fig_e3_time.png", "Mean evacuation time (ticks)", "Evacuation time per strategy")):
        fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
        for ax, mode, sub in zip(axs, ("random", "critical"),
                                 ("Fire starts at a random place", "Fire starts at a critical junction")):
            for k, strat in enumerate(core.STRATEGIES):
                v = [summ[mode][m][strat][key + "_mean"] for m in MAPS]
                e = [summ[mode][m][strat][key + "_ci"] for m in MAPS]
                ax.bar(np.arange(3) + (k - 1.5) * 0.2, v, 0.2, yerr=e, capsize=2.5, color=COL[strat],
                       label=core.STRATEGY_NAMES[strat])
            ax.set_xticks(range(3))
            ax.set_xticklabels([MAP_LABEL[m] for m in MAPS])
            ax.set_title(sub, fontweight="bold")
            ax.grid(axis="y", alpha=0.3)
        axs[0].set_ylabel(yl)
        axs[0].legend(fontsize=8)
        fig.suptitle(ttl + " (mean of 100 runs, error bars = 95% confidence interval)", fontsize=10.5)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, fn), dpi=170)
        plt.close(fig)
    print("e3 done")

# ------------------------------------------------------------------ E4
def e4():
    # (a) convergence of the learned spread probability (fire only, 60 ticks)
    T = 60
    curves = []
    for sd in range(1, 41):
        sim = core.make_sim("factory", "risk_learn", "field", seed=sd, n_agents=0, ignition_mode="critical")
        c = []
        for _ in range(T):
            sim.t += 1
            sim._fire_step()
            c.append(sim.estimator.mean)
        curves.append(c)
    curves = np.array(curves)
    # (b) sensitivity to a wrong prior
    priors = [0.05, 0.12, 0.25, 0.35]
    sens = {}
    for m in ("hospital", "factory"):
        sens[m] = {}
        for pr in priors:
            row = {}
            for strat in ("risk_fixed", "risk_learn"):
                d = [core.make_sim(m, strat, "field", seed=sd, ignition_mode="critical",
                                   prior_mean=pr).run()["dead_pct"] for sd in range(1, 101)]
                row[strat] = {"mean": float(np.mean(d)), "ci": ci95(d)}
            sens[m][str(pr)] = row
        print("e4 sens", m, flush=True)
    save("e4", {"curve_mean": curves.mean(0).tolist(), "curve_std": curves.std(0).tolist(),
                "at10": float(curves[:, 9].mean()), "at30": float(curves[:, 29].mean()), "at60": float(curves[:, 59].mean()),
                "std60": float(curves[:, 59].std()), "sens": sens, "priors": priors})
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axs[0]
    for c in curves[:15]:
        ax.plot(range(1, T + 1), c, color="#c2185b", alpha=0.15, lw=1)
    ax.plot(range(1, T + 1), curves.mean(0), color="#c2185b", lw=2.5, label="mean of 40 runs")
    ax.fill_between(range(1, T + 1), curves.mean(0) - curves.std(0), curves.mean(0) + curves.std(0),
                    color="#c2185b", alpha=0.2, label="+/- 1 std")
    ax.axhline(0.35, color="gray", ls="--", label="true p = 0.35")
    ax.axhline(0.12, color="#ff9800", ls=":", label="prior mean = 0.12")
    ax.set_xlabel("tick")
    ax.set_ylabel("learned p")
    ax.set_title("Learning the fire spread probability", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    for ax, m in zip(axs[1:], ("hospital", "factory")):
        for k, strat in enumerate(("risk_fixed", "risk_learn")):
            v = [sens[m][str(p)][strat]["mean"] for p in priors]
            e = [sens[m][str(p)][strat]["ci"] for p in priors]
            ax.bar(np.arange(len(priors)) + (k - 0.5) * 0.36, v, 0.36, yerr=e, capsize=2.5,
                   color=COL[strat], label=core.STRATEGY_NAMES[strat])
        ax.set_xticks(range(len(priors)))
        ax.set_xticklabels([str(p) for p in priors])
        ax.set_xlabel("prior mean of p given to the planner")
        ax.set_ylabel("Casualties (%)")
        ax.set_title(MAP_LABEL[m] + ": effect of a wrong prior", fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_e4_bayes.png"), dpi=170)
    plt.close(fig)
    print("e4 done")

# ------------------------------------------------------------------ cases / screens / diagrams
def pick_seed(m):
    diffs = {}
    for sd in range(1, 31):
        a = core.make_sim(m, "static", "field", seed=sd, ignition_mode="critical").run()["dead"]
        b = core.make_sim(m, "risk_learn", "field", seed=sd, ignition_mode="critical").run()["dead"]
        diffs[sd] = a - b
    pos = sorted(v for v in diffs.values() if v > 0)
    med = pos[len(pos) // 2] if pos else 0
    sd = min((s for s in diffs if diffs[s] == med), default=1)
    return sd, diffs[sd]


def cases():
    info = {}
    for m in MAPS:
        sd, d = pick_seed(m)
        info[m] = {"seed": sd, "casualties_saved": d}
        fig, axs = plt.subplots(2, 3, figsize=(15, 7.0))
        ticks = (0, 14, 36)
        for r, strat in enumerate(("static", "risk_learn")):
            sim = core.make_sim(m, strat, "astar", seed=sd, ignition_mode="critical")
            sim.plan()
            done = 0
            for c, tk in enumerate(ticks):
                while sim.t < tk:
                    sim.step()
                sm = sim.summary()
                view.draw_world(axs[r, c], sim, True, True, n_paths=6,
                                title="%s  |  tick %d  |  safe %d, casualties %d" %
                                      (core.STRATEGY_NAMES[strat], sim.t, sm["safe"], sm["dead"]))
            while not sim.finished():
                sim.step()
            info[m][strat] = sim.summary()
        fig.suptitle("%s: same fire, two strategies (seed %d)" % (MAP_LABEL[m], sd), fontsize=13, fontweight="bold")
        fig.legend(handles=view.legend_handles(), loc="lower center", ncol=9, fontsize=8.5, frameon=False)
        fig.subplots_adjust(left=0.005, right=0.995, top=0.90, bottom=0.075, hspace=0.30, wspace=0.03)
        fig.savefig(os.path.join(FIG, "fig_case_%s.png" % m), dpi=130)
        plt.close(fig)
        print("case", m, info[m]["seed"], flush=True)
    save("cases", info)
    # maps overview
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
    for ax, m in zip(axs, MAPS):
        w = core.MAPS[m]()
        ax.imshow(view.base_image(w), interpolation="nearest")
        ax.set_title("%s  (%dx%d, %d exits)" % (MAP_LABEL[m], w.w, w.h, len(w.exits)), fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_maps.png"), dpi=150)
    plt.close(fig)
    # search comparison picture
    sim = core.make_sim("factory", "risk_fixed", "field", seed=3, ignition_mode="critical")
    for _ in range(15):
        sim.step()
    cost = sim.build_cost()
    w = sim.world
    far = max((c for c in w.floor_cells if cost[c] != core.INF and sim.occ.get(c) is not None),
              key=lambda c: w.hman[c])
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.7))
    for ax, a, nm in zip(axs, ["bfs", "dijkstra", "greedy", "astar"], ["BFS", "Dijkstra", "Greedy best-first", "A*"]):
        r = core.search(w, far, cost, a)
        img = view.base_image(w).copy()
        for i in range(w.n):
            if sim.burning[i]:
                y, x = divmod(i, w.w)
                img[y, x] = view.fire_color(sim.t - sim.fire_t[i])
        for i in r["explored"]:
            y, x = divmod(i, w.w)
            if w.terrain[i] == core.FLOOR and not sim.burning[i]:
                img[y, x] = img[y, x] * 0.45 + np.array([0.35, 0.65, 0.95]) * 0.55
        ax.imshow(img, interpolation="nearest")
        ax.plot([i % w.w for i in r["path"]], [i // w.w for i in r["path"]], color="#d50000", lw=2)
        ax.plot(far % w.w, far // w.w, "o", color="white", mec="black", ms=7)
        ax.set_title("%s: %d cells expanded, cost %.1f" % (nm, r["expanded"], r["cost"]), fontsize=9.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        info.setdefault("search_demo", {})[a] = {"expanded": r["expanded"], "cost": r["cost"]}
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_search_compare.png"), dpi=150)
    plt.close(fig)
    # risk-aware route vs shortest route: search the test scenarios for a clear example
    best, bs, bsim = None, -1.0, None
    for mk in ("hospital", "factory"):
        for sd in range(1, 41):
            for tk in (10, 16):
                sim = core.make_sim(mk, "risk_learn", "field", seed=sd, ignition_mode="critical")
                for _ in range(tk):
                    sim.step()
                w = sim.world
                cost_r = sim.build_cost()
                cost_p = [core.INF if (w.terrain[i] == core.WALL or sim.burning[i]) else 1.0 for i in range(w.n)]
                expo = lambda p: sum(math.exp(-sim.tfire[c] / sim.risk_tau) for c in p if sim.tfire[c] < core.INF)
                for a_ in sim.agents:
                    if a_.state != "inside":
                        continue
                    p1 = core.search(w, a_.pos, cost_p, "astar")
                    p2 = core.search(w, a_.pos, cost_r, "astar")
                    if p1 and p2 and len(p2["path"]) - len(p1["path"]) >= 5:
                        sc = expo(p1["path"]) - expo(p2["path"])
                        if sc > bs:
                            bs, best, bsim = sc, (a_.pos, p1, p2, mk, sd, tk), sim
    sim = bsim
    w = sim.world
    expo = lambda p: sum(math.exp(-sim.tfire[c] / sim.risk_tau) for c in p if sim.tfire[c] < core.INF)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    view.draw_world(ax, sim, True, False)
    if best:
        s0, p1, p2, mk, sd, tk = best
        ax.plot([i % w.w for i in p1["path"]], [i // w.w for i in p1["path"]], color="#1565c0", lw=3, ls="--",
                label="Shortest route (%d steps)" % (len(p1["path"]) - 1))
        ax.plot([i % w.w for i in p2["path"]], [i // w.w for i in p2["path"]], color="#00c853", lw=3,
                label="Risk-aware route (%d steps)" % (len(p2["path"]) - 1))
        ax.plot(s0 % w.w, s0 // w.w, "o", color="white", mec="black", ms=10, zorder=6)
        info["risk_demo"] = {"map": mk, "seed": sd, "tick": tk, "short_steps": len(p1["path"]) - 1,
                             "risk_steps": len(p2["path"]) - 1,
                             "short_exposure": expo(p1["path"]), "risk_exposure": expo(p2["path"])}
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("%s: shortest route and risk-aware route for the same person (tick %d)" % (sim.world.name, sim.t), fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_risk_route.png"), dpi=150)
    plt.close(fig)
    save("cases", info)
    print("cases done")


def screens():
    import app
    shots = [("hospital", "risk_learn", "astar", 14, "fig_gui_hospital.png"),
             ("factory", "risk_learn", "field", 30, "fig_gui_factory.png"),
             ("office", "replan", "astar", 38, "fig_gui_office.png")]
    for m, strat, pl, n, fn in shots:
        a = app.App(m, strat, pl, "critical", headless=True)
        a.seed = 3
        a.new_scenario(keep_seed=True)
        a.advance(n)
        a.save(os.path.join(FIG, fn), dpi=110)
        plt.close(a.fig)
    print("screens done")


def diagrams():
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    def box(x, y, w, h, txt, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    fc=col, ec="#37474f", lw=1.6))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9.5, fontweight="bold")

    def arr(x1, y1, x2, y2, txt=None):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#37474f"))
        if txt:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.17, txt, ha="center", fontsize=8, style="italic")
    box(0.2, 3.7, 2.4, 1.2, "Building map\n(walls, exits,\nfuel zones)", "#eceff1")
    box(0.2, 1.4, 2.4, 1.2, "Fire sensors\n(simulated fire\nspread model)", "#ffe0b2")
    box(3.6, 1.4, 2.6, 1.2, "Bayesian learner\nBeta posterior of\nspread probability", "#f8bbd0")
    box(3.6, 3.7, 2.6, 1.2, "Fire-arrival\npredictor\n(Dijkstra, 1/p)", "#e1bee7")
    box(7.2, 3.7, 2.4, 1.2, "Risk-aware\ncost map\n1 + W*exp(-T/tau)", "#d1c4e9")
    box(7.2, 1.4, 2.4, 1.2, "Planner\nA* per person or\nshared flow field", "#bbdefb")
    box(10.4, 1.4, 2.4, 1.2, "Guidance of\npeople\n(move / wait / reroute)", "#c8e6c9")
    box(10.4, 3.7, 2.4, 1.2, "Live display\nmap, charts,\nplanning time", "#fff9c4")
    arr(2.6, 2.0, 3.6, 2.0, "burning cells")
    arr(4.9, 2.6, 4.9, 3.7, "p-hat")
    arr(2.6, 4.3, 3.6, 4.3)
    arr(6.2, 4.3, 7.2, 4.3, "T(c)")
    arr(8.4, 3.7, 8.4, 2.6, "cost[c]")
    arr(9.6, 2.0, 10.4, 2.0, "routes")
    arr(11.6, 2.6, 11.6, 3.7, "state")
    ax.annotate("", xy=(1.4, 1.4), xytext=(11.6, 1.4),
                arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#c62828", connectionstyle="arc3,rad=-0.12"))
    ax.text(6.5, 0.45, "feedback every tick: people move, the fire spreads, the plan is updated", ha="center",
            fontsize=9.5, color="#c62828", style="italic")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_architecture.png"), dpi=160)
    plt.close(fig)
    print("diagrams done")


if __name__ == "__main__":
    cmds = sys.argv[1:] or ["all"]
    table = {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "cases": cases, "screens": screens, "diagrams": diagrams}
    for c in cmds:
        if c == "all":
            for f in table.values():
                f()
        else:
            table[c]()
