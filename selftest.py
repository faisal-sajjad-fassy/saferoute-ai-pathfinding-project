
import random
import core


def check(name, ok):
    print("%-70s %s" % (name, "PASS" if ok else "FAIL"))
    return ok


def run():
    rnd = random.Random(5)
    allok = True
    # 1. A* = Dijkstra (optimal), flow field gives the same cost, BFS optimal for unit cost
    bad_astar = bad_field = bad_bfs = n = 0
    greedy_worse = 0
    for key, mk in core.MAPS.items():
        for seed in range(1, 9):
            sim = core.make_sim(key, "risk_fixed", "field", seed=seed, ignition_mode="critical")
            for _ in range(rnd.randint(5, 25)):
                sim.step()
            cost = sim.build_cost()
            field = core.flow_field(sim.world, cost)
            starts = [c for c in sim.world.floor_cells if cost[c] != core.INF]
            for s in rnd.sample(starts, 25):
                d = core.search(sim.world, s, cost, "dijkstra")
                a = core.search(sim.world, s, cost, "astar")
                g = core.search(sim.world, s, cost, "greedy")
                if d is None:
                    continue
                n += 1
                bad_astar += abs(a["cost"] - d["cost"]) > 1e-9
                bad_field += abs(field[s] - d["cost"]) > 1e-9
                greedy_worse += g["cost"] > d["cost"] + 1e-9
            unit = [1.0 if cost[i] != core.INF else core.INF for i in range(sim.world.n)]
            for s in rnd.sample(starts, 10):
                b = core.search(sim.world, s, unit, "bfs")
                d = core.search(sim.world, s, unit, "dijkstra")
                bad_bfs += int(((b is None) != (d is None)) or (b is not None and abs(b["cost"] - d["cost"]) > 1e-9))
    allok &= check("A* path cost == Dijkstra path cost (%d queries)" % n, bad_astar == 0)
    allok &= check("Flow-field cost == Dijkstra path cost (%d queries)" % n, bad_field == 0)
    allok &= check("BFS optimal when all step costs are equal", bad_bfs == 0)
    print("   (greedy best-first was NOT optimal in %d of %d queries, as expected)" % (greedy_worse, n))
    # 2. heuristic consistency h(n) <= c(n,n') + h(n')
    bad = 0
    for key, mk in core.MAPS.items():
        w = mk()
        for u in range(w.n):
            for v in w.nbrs[u]:
                if w.hman[u] > 1 + w.hman[v]:
                    bad += 1
    allok &= check("Manhattan-to-nearest-exit heuristic is consistent on all maps", bad == 0)
    # 3. Bayesian estimator converges
    est = core.BetaEstimator(1.5, 10.5)
    r = random.Random(3)
    t = s_ = 0
    for _ in range(500):
        t += 1
        s_ += r.random() < 0.35
    est.update(t, s_)
    allok &= check("Beta posterior mean approaches the true p (0.35): %.3f" % est.mean, abs(est.mean - 0.35) < 0.05)
    # 4. Same seed -> same fire for every strategy (paired experiment)
    fires = []
    for st in core.STRATEGIES:
        sim = core.make_sim("factory", st, "field", seed=11, ignition_mode="critical")
        for _ in range(25):
            sim.step()
        fires.append(bytes(sim.burning))
    allok &= check("Fire evolution is identical for all strategies with the same seed", len(set(fires)) == 1)
    # 5. A* planner and flow-field planner both finish the evacuation
    r1 = core.make_sim("hospital", "risk_learn", "astar", seed=4).run()
    r2 = core.make_sim("hospital", "risk_learn", "field", seed=4).run()
    allok &= check("Both planners finish every scenario (inside = 0): %d / %d" % (r1["inside"], r2["inside"]),
                   r1["inside"] == 0 and r2["inside"] == 0)
    print("ALL TESTS PASSED" if allok else "SOME TESTS FAILED")
    return allok


if __name__ == "__main__":
    run()
