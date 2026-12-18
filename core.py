
import heapq
import math
import random
import time
from collections import deque

FLOOR, WALL, EXIT = 0, 1, 2
INF = float("inf")

# ---------------------------------------------------------------------------
# 1. World and maps
# ---------------------------------------------------------------------------


class World:
    """A rectangular grid. Cell index i = y * w + x. Moves are 4-directional."""

    def __init__(self, name, rows):
        self.name = name
        self.h = len(rows)
        self.w = len(rows[0])
        n = self.w * self.h
        self.n = n
        self.terrain = [FLOOR] * n
        self.fuel = [1.0] * n          # 1.0 = normal floor, 1.6 = high fuel (storage)
        self.exits = []
        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                i = y * self.w + x
                if ch == "#":
                    self.terrain[i] = WALL
                elif ch == "E":
                    self.terrain[i] = EXIT
                    self.exits.append(i)
                elif ch == "f":
                    self.fuel[i] = 1.6
        self.nbrs = [[] for _ in range(n)]
        for y in range(self.h):
            for x in range(self.w):
                i = y * self.w + x
                if self.terrain[i] == WALL:
                    continue
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < self.w and 0 <= ny < self.h:
                        j = ny * self.w + nx
                        if self.terrain[j] != WALL:
                            self.nbrs[i].append(j)
        self.floor_cells = [i for i in range(n) if self.terrain[i] == FLOOR]
        # Manhattan distance to the nearest exit (heuristic for A*)
        self.hman = [min(abs(i % self.w - e % self.w) + abs(i // self.w - e // self.w)
                         for e in self.exits) for i in range(n)]

    def xy(self, i):
        return i % self.w, i // self.w

    def critical_cells(self, top_fraction=0.15):
        """Floor cells that the largest number of shortest evacuation routes pass through."""
        if getattr(self, "_critical", None) is None:
            cost = [1.0 if t != WALL else INF for t in self.terrain]
            d = flow_field(self, cost)
            use = [0] * self.n
            for s in self.floor_cells:
                u = s
                for _ in range(self.n):
                    if self.terrain[u] == EXIT:
                        break
                    use[u] += 1
                    u = min(self.nbrs[u], key=lambda v: (d[v], v))
            ranked = sorted(self.floor_cells, key=lambda i: (-use[i], i))
            k = max(1, int(len(ranked) * top_fraction))
            self._critical = ranked[:k]
        return self._critical


def _blank(w, h):
    return [["#"] * w for _ in range(h)]


def _rows(g):
    return ["".join(r) for r in g]


def _carve_rooms(g, x_starts, room_w, y0, y1, door_y, fuel=False):
    for xa in x_starts:
        for y in range(y0, y1 + 1):
            for x in range(xa, xa + room_w):
                g[y][x] = "f" if fuel else "."
        g[door_y][xa + room_w // 2] = "."


def hospital_ward():
    """Two long corridors crossing, 16 rooms, 4 exits."""
    w, h = 53, 25
    g = _blank(w, h)
    for y in range(11, 14):
        for x in range(1, w - 1):
            g[y][x] = "."
    for x in range(25, 28):
        for y in range(1, h - 1):
            g[y][x] = "."
    left = [1, 7, 13, 19]
    right = [29, 35, 41, 47]
    for k, xa in enumerate(left + right):
        _carve_rooms(g, [xa], 5, 1, 9, 10, fuel=(k == 3))     # top rooms
        _carve_rooms(g, [xa], 5, 15, 23, 14, fuel=(k == 5))   # bottom rooms
    for (x, y) in ((0, 12), (w - 1, 12), (26, 0), (26, h - 1)):
        g[y][x] = "E"
    return World("Hospital ward", _rows(g))


def factory_floor():
    """Open hall with machine blocks, narrow aisles, a chemical store, 4 exits."""
    w, h = 55, 27
    g = _blank(w, h)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            g[y][x] = "."
    for x0 in (5, 15, 25, 35, 45):
        for y0 in (3, 9, 15, 21):
            for y in range(y0, y0 + 3):
                for x in range(x0, x0 + 6):
                    g[y][x] = "#"
    for y in range(6, 9):                   # chemical store (high fuel)
        for x in range(36, 48):
            g[y][x] = "f"
    for y in range(18, 21):
        for x in range(2, 10):
            g[y][x] = "f"
    for (x, y) in ((0, 13), (w - 1, 13), (27, 0), (27, h - 1)):
        g[y][x] = "E"
    return World("Factory floor", _rows(g))


def office_building():
    """One corridor, 8 rooms, only two narrow exits (bottleneck case)."""
    w, h = 41, 24
    g = _blank(w, h)
    for y in range(11, 13):
        for x in range(1, w - 1):
            g[y][x] = "."
    starts = [1, 11, 21, 31]
    for k, xa in enumerate(starts):
        _carve_rooms(g, [xa], 9, 1, 9, 10, fuel=(k == 2))
        _carve_rooms(g, [xa], 9, 14, 22, 13)
    g[11][0] = "E"
    g[12][w - 1] = "E"
    return World("Office building", _rows(g))


MAPS = {"hospital": hospital_ward, "factory": factory_floor, "office": office_building}
AGENTS_PER_MAP = {"hospital": 70, "factory": 90, "office": 60}

# ---------------------------------------------------------------------------
# 2. Search algorithms (single agent, any exit is a goal)
# ---------------------------------------------------------------------------


def unit_cost(world):
    return [1.0 if t != WALL else INF for t in world.terrain]


def search(world, start, cost, algo="astar"):
    """
    Find a path from start to the nearest exit.
    algo: 'bfs' | 'dijkstra' | 'greedy' | 'astar'
    cost[v] = cost of ENTERING cell v (INF = blocked).
    Returns dict(path, cost, expanded)
    """
    nb = world.nbrs
    expanded = 0
    parent = {start: None}
    order = []                       # cells in the order they were expanded
    if algo == "bfs":
        q = deque([start])
        seen = {start}
        while q:
            u = q.popleft()
            expanded += 1
            order.append(u)
            if world.terrain[u] == EXIT:
                return _finish(parent, u, cost, expanded, order)
            for v in nb[u]:
                if v not in seen and cost[v] != INF:
                    seen.add(v)
                    parent[v] = u
                    q.append(v)
        return None
    h = world.hman
    g = {start: 0.0}
    closed = set()
    if algo == "dijkstra":
        prio = lambda gv, v: gv
    elif algo == "greedy":
        prio = lambda gv, v: h[v]
    else:
        prio = lambda gv, v: gv + h[v]
    heap = [(prio(0.0, start), 0.0, start)]
    while heap:
        _, gu, u = heapq.heappop(heap)
        if u in closed:
            continue
        closed.add(u)
        expanded += 1
        order.append(u)
        if world.terrain[u] == EXIT:
            return _finish(parent, u, cost, expanded, order)
        for v in nb[u]:
            c = cost[v]
            if c == INF or v in closed:
                continue
            ng = gu + c
            if algo == "greedy":
                if v not in g:
                    g[v] = ng
                    parent[v] = u
                    heapq.heappush(heap, (prio(ng, v), ng, v))
            elif ng < g.get(v, INF):
                g[v] = ng
                parent[v] = u
                heapq.heappush(heap, (prio(ng, v), ng, v))
    return None


def _finish(parent, goal, cost, expanded, order=None):
    path = []
    u = goal
    while u is not None:
        path.append(u)
        u = parent[u]
    path.reverse()
    total = sum(cost[v] for v in path[1:])
    return {"path": path, "cost": total, "expanded": expanded, "explored": order or []}


def astar_extra(world, start, cost, extra):
    """A* where 'extra' (dict cell -> added cost) is added on top of cost."""
    nb = world.nbrs
    h = world.hman
    g = {start: 0.0}
    parent = {start: None}
    closed = set()
    heap = [(h[start], 0.0, start)]
    while heap:
        _, gu, u = heapq.heappop(heap)
        if u in closed:
            continue
        closed.add(u)
        if world.terrain[u] == EXIT:
            path = []
            while u is not None:
                path.append(u)
                u = parent[u]
            path.reverse()
            return path
        for v in nb[u]:
            c = cost[v]
            if c == INF or v in closed:
                continue
            ng = gu + c + extra.get(v, 0.0)
            if ng < g.get(v, INF):
                g[v] = ng
                parent[v] = u
                heapq.heappush(heap, (ng + h[v], ng, v))
    return None

# ---------------------------------------------------------------------------
# 3. Shared flow field: multi-source Dijkstra started at all exits
# ---------------------------------------------------------------------------


def flow_field(world, cost):
    """d[u] = cheapest cost to reach ANY exit from u (cost of entering cells)."""
    d = [INF] * world.n
    heap = []
    for e in world.exits:
        d[e] = 0.0
        heap.append((0.0, e))
    heapq.heapify(heap)
    nb = world.nbrs
    while heap:
        dv, v = heapq.heappop(heap)
        if dv > d[v]:
            continue
        cv = cost[v]
        if cv == INF:
            continue
        nd = dv + cv
        for u in nb[v]:
            if nd < d[u]:
                d[u] = nd
                heapq.heappush(heap, (nd, u))
    return d

# ---------------------------------------------------------------------------
# 5. Bayesian estimator for the fire spread probability
# ---------------------------------------------------------------------------


class BetaEstimator:
    """Beta(alpha, beta) posterior for a Bernoulli probability p."""

    def __init__(self, alpha, beta):
        self.alpha0, self.beta0 = alpha, beta
        self.alpha, self.beta = alpha, beta
        self.trials = 0

    def update(self, trials, successes):
        self.alpha += successes
        self.beta += trials - successes
        self.trials += trials

    @property
    def mean(self):
        return self.alpha / (self.alpha + self.beta)

    @property
    def std(self):
        s = self.alpha + self.beta
        return math.sqrt(self.alpha * self.beta / (s * s * (s + 1.0)))

# ---------------------------------------------------------------------------
# 4 + 6 + 7. Simulation
# ---------------------------------------------------------------------------

STRATEGIES = ["static", "replan", "risk_fixed", "risk_learn"]
STRATEGY_NAMES = {
    "static": "Static plan",
    "replan": "Replanning (shortest)",
    "risk_fixed": "Risk-aware (fixed p)",
    "risk_learn": "Risk-aware + learning",
}


class Agent:
    __slots__ = ("pos", "state", "delay", "path", "waits", "t_out")

    def __init__(self, pos, delay):
        self.pos = pos
        self.state = "inside"      # inside | safe | dead
        self.delay = delay         # reaction time before moving
        self.path = []
        self.waits = 0
        self.t_out = None


class Sim:
    def __init__(self, world, n_agents, strategy="risk_learn", planner="field", seed=1,
                 p_true=0.35, tmax=300, prior_mean=0.12, prior_strength=12.0,
                 risk_w=6.0, risk_tau=8.0, replan_every=4, ignitions=1, ignition_mode="random"):
        self.world = world
        self.strategy = strategy
        self.planner = planner
        self.seed = seed
        self.p_true = p_true
        self.tmax = tmax
        self.risk_w = risk_w
        self.risk_tau = risk_tau
        self.replan_every = replan_every
        self.prior_mean = prior_mean
        self.prior_strength = prior_strength
        self.rng_fire = random.Random(seed * 1000 + 1)
        self.rng_agent = random.Random(seed * 1000 + 2)
        self.rng_move = random.Random(seed * 1000 + 3)
        n = world.n
        self.t = 0
        self.burning = bytearray(n)
        self.fire_t = [-1] * n
        self.fire_list = []
        self.estimator = BetaEstimator(prior_mean * prior_strength, (1 - prior_mean) * prior_strength)
        # ignition points (same for every strategy with the same seed)
        fuel_cells = [i for i in world.floor_cells if world.fuel[i] > 1.0]
        crit = world.critical_cells() if ignition_mode == "critical" else None
        for k in range(ignitions):
            if crit:
                c = self.rng_fire.choice(crit)
            elif fuel_cells and self.rng_fire.random() < 0.5:
                c = self.rng_fire.choice(fuel_cells)
            else:
                c = self.rng_fire.choice(world.floor_cells)
            self._ignite(c)
        # agents
        spots = [c for c in world.floor_cells if not self.burning[c]]
        self.rng_agent.shuffle(spots)
        self.agents = []
        for c in spots[:n_agents]:
            self.agents.append(Agent(c, self.rng_agent.randint(0, 6)))
        self.occ = {a.pos: a for a in self.agents}
        # history
        self.hist = {"t": [], "safe": [], "dead": [], "inside": [], "p_hat": [], "p_std": [],
                     "plan_ms": [], "fire": []}
        self.field = None
        self.cost = unit_cost(world)
        self.tfire = [INF] * n
        self.last_plan_ms = 0.0
        self.expanded_total = 0
        self._static_ready = False

    # -------- fire --------
    def _ignite(self, c):
        if not self.burning[c] and self.world.terrain[c] == FLOOR:
            self.burning[c] = 1
            self.fire_t[c] = self.t
            self.fire_list.append(c)
            return True
        return False

    def ignite_at(self, c):
        """Used by the GUI when the user clicks on the map."""
        ok = self._ignite(c)
        if ok and c in self.occ:
            self._kill(self.occ[c])
        return ok

    def _fire_step(self):
        w = self.world
        cnt = {}
        for b in self.fire_list:
            for v in w.nbrs[b]:
                if not self.burning[v] and w.terrain[v] == FLOOR:
                    cnt[v] = cnt.get(v, 0) + 1
        trials = successes = 0
        new = []
        rnd = self.rng_fire.random
        for v in sorted(cnt):
            k = cnt[v]
            pv = min(0.95, self.p_true * w.fuel[v])
            ignite = rnd() < 1.0 - (1.0 - pv) ** k
            if k == 1 and w.fuel[v] == 1.0:      # clean Bernoulli trial for the estimator
                trials += 1
                successes += 1 if ignite else 0
            if ignite:
                new.append(v)
        self.estimator.update(trials, successes)
        for v in new:
            self._ignite(v)
            a = self.occ.get(v)
            if a is not None:
                self._kill(a)
        # keep list short: only cells that still have a healthy neighbour matter
        self.fire_list = [b for b in self.fire_list
                          if any(not self.burning[v] and w.terrain[v] == FLOOR for v in w.nbrs[b])]

    def _kill(self, a):
        a.state = "dead"
        a.t_out = self.t
        self.occ.pop(a.pos, None)

    # -------- prediction and cost map --------
    def p_for_planning(self):
        if self.strategy == "risk_learn":
            return self.estimator.mean
        return self.prior_mean

    def fire_arrival_times(self, p_hat):
        """Dijkstra from burning cells, edge cost = expected ticks = 1/(p*fuel)."""
        w = self.world
        T = [INF] * w.n
        heap = []
        for i in range(w.n):
            if self.burning[i]:
                T[i] = 0.0
                heap.append((0.0, i))
        heapq.heapify(heap)
        p_hat = min(0.95, max(0.02, p_hat))
        while heap:
            tu, u = heapq.heappop(heap)
            if tu > T[u]:
                continue
            for v in w.nbrs[u]:
                if w.terrain[v] != FLOOR:
                    continue
                nt = tu + 1.0 / min(0.95, p_hat * w.fuel[v])
                if nt < T[v]:
                    T[v] = nt
                    heapq.heappush(heap, (nt, v))
        return T

    def build_cost(self):
        w = self.world
        if self.strategy in ("risk_fixed", "risk_learn"):
            self.tfire = self.fire_arrival_times(self.p_for_planning())
            tf = self.tfire
            cost = [1.0 + self.risk_w * math.exp(-tf[i] / self.risk_tau) if tf[i] < INF else 1.0
                    for i in range(w.n)]
        else:
            cost = [1.0] * w.n
        for i in range(w.n):
            if w.terrain[i] == WALL or self.burning[i]:
                cost[i] = INF
        return cost

    # -------- planning --------
    def plan(self):
        t0 = time.perf_counter()
        active = [a for a in self.agents if a.state == "inside"]
        if self.strategy == "static":
            if not self._static_ready:
                self.cost = self.build_cost()
                if self.planner == "field":
                    self.field = flow_field(self.world, self.cost)
                else:
                    for a in active:
                        a.path = self._path_for(a)
                self._static_ready = True
        else:
            self.cost = self.build_cost()
            if self.planner == "field":
                self.field = flow_field(self.world, self.cost)
            else:
                for a in active:
                    need = (not a.path or self.t % self.replan_every == 0
                            or a.waits >= 2 or self.cost[a.path[0]] == INF)
                    if need:
                        a.path = self._path_for(a)
        self.last_plan_ms = (time.perf_counter() - t0) * 1000.0

    def _path_for(self, a):
        extra = {}
        if a.waits >= 2:
            for c in self.occ:
                if abs(c % self.world.w - a.pos % self.world.w) + abs(c // self.world.w - a.pos // self.world.w) <= 2:
                    extra[c] = 4.0
        p = astar_extra(self.world, a.pos, self.cost, extra)
        a.waits = 0
        return p[1:] if p else []

    # -------- movement --------
    def _next_cell(self, a, used_exit):
        w = self.world
        if self.planner == "field":
            d, cost = self.field, self.cost
            best = None
            bv = INF
            for v in w.nbrs[a.pos]:
                if cost[v] == INF or self.burning[v]:
                    continue
                val = cost[v] + d[v]
                if val < bv:
                    bv, best = val, v
            if best is None or bv == INF:
                return None
            if w.terrain[best] == EXIT or (best not in self.occ):
                return best
            # best cell occupied: take a free neighbour that is almost as good
            alt, av = None, INF
            for v in w.nbrs[a.pos]:
                if cost[v] == INF or v in self.occ or self.burning[v]:
                    continue
                val = cost[v] + d[v]
                if val < av and val <= bv + 1.5:
                    av, alt = val, v
            return alt
        # A* mode: follow stored path
        if not a.path:
            return None
        v = a.path[0]
        if self.cost[v] == INF or self.burning[v]:
            return None
        if self.world.terrain[v] != EXIT and v in self.occ:
            return None
        return v

    def _move_agents(self):
        order = [a for a in self.agents if a.state == "inside"]
        self.rng_move.shuffle(order)
        used_exit = set()
        for a in order:
            if a.delay > 0:
                a.delay -= 1
                continue
            v = self._next_cell(a, used_exit)
            if v is None:
                a.waits += 1
                continue
            if self.world.terrain[v] == EXIT:
                if v in used_exit:           # one person per exit cell per tick
                    a.waits += 1
                    continue
                used_exit.add(v)
                self.occ.pop(a.pos, None)
                a.pos = v
                a.state = "safe"
                a.t_out = self.t
                continue
            self.occ.pop(a.pos, None)
            a.pos = v
            self.occ[v] = a
            a.waits = 0
            if self.planner == "astar" and a.path and a.path[0] == v:
                a.path.pop(0)

    # -------- main step --------
    def step(self):
        if self.finished():
            return
        self.t += 1
        self.plan()
        self._move_agents()
        self._fire_step()
        self._record()

    def finished(self):
        return self.t >= self.tmax or not any(a.state == "inside" for a in self.agents)

    def _record(self):
        h = self.hist
        h["t"].append(self.t)
        h["safe"].append(sum(1 for a in self.agents if a.state == "safe"))
        h["dead"].append(sum(1 for a in self.agents if a.state == "dead"))
        h["inside"].append(sum(1 for a in self.agents if a.state == "inside"))
        h["p_hat"].append(self.estimator.mean)
        h["p_std"].append(self.estimator.std)
        h["plan_ms"].append(self.last_plan_ms)
        h["fire"].append(sum(self.burning))

    def run(self):
        while not self.finished():
            self.step()
        return self.summary()

    def summary(self):
        safe = [a for a in self.agents if a.state == "safe"]
        dead = [a for a in self.agents if a.state == "dead"]
        n = len(self.agents)
        return {
            "n": n,
            "safe": len(safe),
            "dead": len(dead),
            "inside": n - len(safe) - len(dead),
            "safe_pct": 100.0 * len(safe) / n,
            "dead_pct": 100.0 * len(dead) / n,
            "mean_time": (sum(a.t_out for a in safe) / len(safe)) if safe else float("nan"),
            "ticks": self.t,
            "plan_ms": (sum(self.hist["plan_ms"]) / len(self.hist["plan_ms"])) if self.hist["plan_ms"] else 0.0,
            "fire_cells": sum(self.burning),
        }


def make_sim(map_key, strategy="risk_learn", planner="field", seed=1, n_agents=None, **kw):
    world = MAPS[map_key]()
    return Sim(world, n_agents or AGENTS_PER_MAP[map_key], strategy, planner, seed, **kw)
