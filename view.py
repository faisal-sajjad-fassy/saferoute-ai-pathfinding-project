
import math
import numpy as np
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import core

C_WALL = (0.16, 0.18, 0.22)
C_FLOOR = (0.96, 0.96, 0.94)
C_FUEL = (0.99, 0.89, 0.64)
C_EXIT = (0.12, 0.68, 0.36)


def base_image(world):
    img = np.zeros((world.h, world.w, 3))
    for i in range(world.n):
        y, x = divmod(i, world.w)
        if world.terrain[i] == core.WALL:
            img[y, x] = C_WALL
        elif world.terrain[i] == core.EXIT:
            img[y, x] = C_EXIT
        elif world.fuel[i] > 1.0:
            img[y, x] = C_FUEL
        else:
            img[y, x] = C_FLOOR
    return img


def fire_color(age):
    a = min(1.0, max(0.0, age / 30.0))
    young, old = np.array([1.0, 0.80, 0.10]), np.array([0.70, 0.08, 0.04])
    return tuple(young * (1 - a) + old * a)


def follow_field(sim, start, limit=400):
    """Path an agent would take by walking down the flow field (used for drawing)."""
    w = sim.world
    path = [start]
    u = start
    for _ in range(limit):
        if w.terrain[u] == core.EXIT:
            break
        best, bv = None, core.INF
        for v in w.nbrs[u]:
            if sim.cost[v] == core.INF:
                continue
            val = sim.cost[v] + sim.field[v]
            if val < bv:
                bv, best = val, v
        if best is None or best in path:
            break
        path.append(best)
        u = best
    return path


def draw_world(ax, sim, show_risk=True, show_paths=True, n_paths=8, title=None):
    w = sim.world
    img = base_image(w)
    for i in range(w.n):
        if sim.burning[i]:
            y, x = divmod(i, w.w)
            img[y, x] = fire_color(sim.t - sim.fire_t[i])
    if show_risk and sim.strategy in ("risk_fixed", "risk_learn") and sim.fire_list:
        for i in range(w.n):
            if not sim.burning[i] and w.terrain[i] == core.FLOOR and sim.tfire[i] < core.INF:
                a = 0.55 * math.exp(-sim.tfire[i] / sim.risk_tau)
                if a > 0.03:
                    y, x = divmod(i, w.w)
                    img[y, x] = img[y, x] * (1 - a) + np.array([0.75, 0.15, 0.65]) * a
    ax.clear()
    ax.imshow(img, interpolation="nearest", origin="upper")
    # paths of a few agents
    if show_paths and sim.cost is not None:
        shown = 0
        for a in sim.agents:
            if a.state != "inside" or shown >= n_paths:
                continue
            if sim.planner == "field" and sim.field is not None:
                p = follow_field(sim, a.pos)
            else:
                p = [a.pos] + list(a.path)
            if len(p) > 1:
                xs = [i % w.w for i in p]
                ys = [i // w.w for i in p]
                ax.plot(xs, ys, color=(0.05, 0.55, 0.85), lw=1.4, alpha=0.9, zorder=3)
                shown += 1
    inside = [a for a in sim.agents if a.state == "inside"]
    dead = [a for a in sim.agents if a.state == "dead"]
    if inside:
        ax.scatter([a.pos % w.w for a in inside], [a.pos // w.w for a in inside],
                   s=26, c=[(0.08, 0.30, 0.85)], edgecolors="white", linewidths=0.5, zorder=4)
    if dead:
        ax.scatter([a.pos % w.w for a in dead], [a.pos // w.w for a in dead],
                   s=30, c="black", marker="x", linewidths=1.3, zorder=5)
    ax.set_xlim(-0.5, w.w - 0.5)
    ax.set_ylim(w.h - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold")


def legend_handles():
    return [
        Patch(facecolor=C_WALL, label="Wall"),
        Patch(facecolor=C_FUEL, edgecolor="gray", label="High-fuel floor"),
        Patch(facecolor=C_EXIT, label="Exit"),
        Patch(facecolor=fire_color(0), label="New fire"),
        Patch(facecolor=fire_color(40), label="Old fire"),
        Patch(facecolor=(0.75, 0.15, 0.65), alpha=0.5, label="Predicted risk"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=(0.08, 0.30, 0.85), markersize=7, label="Person"),
        Line2D([0], [0], marker="x", color="black", lw=0, markersize=7, label="Casualty"),
        Line2D([0], [0], color=(0.05, 0.55, 0.85), lw=1.6, label="Planned route"),
    ]
