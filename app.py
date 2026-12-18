
import sys
import matplotlib
if "--headless" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.animation import FuncAnimation
import core
import view

MAP_KEYS = list(core.MAPS.keys())
PLANNERS = ["astar", "field"]
PLANNER_NAMES = {"astar": "A* per person", "field": "Shared flow field"}
SPEEDS = [1, 2, 4, 8]


class App:
    def __init__(self, map_key="hospital", strategy="risk_learn", planner="astar",
                 ignition="critical", headless=False):
        self.map_key, self.strategy, self.planner = map_key, strategy, planner
        self.ignition = ignition
        self.seed = 1
        self.playing = False
        self.speed_i = 0
        self.show_risk = True
        self.show_paths = True
        self.headless = headless
        self.fig = plt.figure(figsize=(14, 8.4))
        try:
            self.fig.canvas.manager.set_window_title("SafeRoute - AI evacuation planner")
        except Exception:
            pass
        self.fig.patch.set_facecolor("#f4f5f7")
        self.ax_map = self.fig.add_axes([0.015, 0.285, 0.60, 0.64])
        self.ax_cnt = self.fig.add_axes([0.675, 0.72, 0.30, 0.19])
        self.ax_p = self.fig.add_axes([0.675, 0.46, 0.30, 0.19])
        self.ax_ms = self.fig.add_axes([0.675, 0.215, 0.30, 0.15])
        self.title = self.fig.text(0.015, 0.955, "", fontsize=15, fontweight="bold")
        self.info = self.fig.text(0.015, 0.262, "", fontsize=10.5, family="monospace", va="top")
        self.fig.legend(handles=view.legend_handles(), loc="lower left", ncol=9, fontsize=8.5,
                        frameon=False, bbox_to_anchor=(0.012, 0.085), columnspacing=1.2, handletextpad=0.5)
        self._make_buttons()
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.new_scenario(keep_seed=True)
        if not headless:
            self.anim = FuncAnimation(self.fig, self._frame, interval=70, cache_frame_data=False)

    # ---------- widgets ----------
    def _make_buttons(self):
        specs = [("Play/Pause", self.toggle_play), ("Step", self.step_once), ("New scenario", self.new_scenario),
                 ("Map", self.next_map), ("Strategy", self.next_strategy), ("Planner", self.next_planner),
                 ("Speed", self.next_speed), ("Risk map", self.toggle_risk), ("Routes", self.toggle_paths)]
        self.buttons = []
        x0, wbtn, gap = 0.015, 0.100, 0.008
        for k, (label, fn) in enumerate(specs):
            ax = self.fig.add_axes([x0 + k * (wbtn + gap), 0.02, wbtn, 0.05])
            b = Button(ax, label, color="#dfe3ea", hovercolor="#c9d1de")
            b.on_clicked(lambda ev, f=fn: f())
            self.buttons.append(b)

    # ---------- actions ----------
    def new_scenario(self, keep_seed=False):
        if not keep_seed:
            self.seed += 1
        self.sim = core.make_sim(self.map_key, self.strategy, self.planner, seed=self.seed,
                                 ignition_mode=self.ignition)
        self.sim.plan()                       # show the first plan before time starts
        self.playing = False
        self.refresh()

    def toggle_play(self):
        self.playing = not self.playing
        self.refresh()

    def step_once(self):
        self.sim.step()
        self.refresh()

    def advance(self, n):
        for _ in range(n):
            self.sim.step()
        self.refresh()

    def next_map(self):
        self.map_key = MAP_KEYS[(MAP_KEYS.index(self.map_key) + 1) % len(MAP_KEYS)]
        self.new_scenario(keep_seed=True)

    def next_strategy(self):
        s = core.STRATEGIES
        self.strategy = s[(s.index(self.strategy) + 1) % len(s)]
        self.new_scenario(keep_seed=True)

    def next_planner(self):
        self.planner = PLANNERS[(PLANNERS.index(self.planner) + 1) % len(PLANNERS)]
        self.new_scenario(keep_seed=True)

    def next_speed(self):
        self.speed_i = (self.speed_i + 1) % len(SPEEDS)
        self.refresh()

    def toggle_risk(self):
        self.show_risk = not self.show_risk
        self.refresh()

    def toggle_paths(self):
        self.show_paths = not self.show_paths
        self.refresh()

    def on_click(self, ev):
        if ev.inaxes is self.ax_map and ev.xdata is not None:
            x, y = int(round(ev.xdata)), int(round(ev.ydata))
            w = self.sim.world
            if 0 <= x < w.w and 0 <= y < w.h:
                if self.sim.ignite_at(y * w.w + x):
                    self.sim.plan()
                    self.refresh()

    def on_key(self, ev):
        k = ev.key
        table = {" ": self.toggle_play, "n": self.step_once, "r": self.new_scenario, "m": self.next_map,
                 "s": self.next_strategy, "p": self.next_planner, "h": self.toggle_risk,
                 "l": self.toggle_paths, "+": self.next_speed, "-": self.next_speed}
        if k in table:
            table[k]()

    def _frame(self, _):
        if self.playing and not self.sim.finished():
            for _ in range(SPEEDS[self.speed_i]):
                self.sim.step()
            self.refresh()
        elif self.playing:
            self.playing = False
            self.refresh()

    # ---------- drawing ----------
    def refresh(self):
        s = self.sim
        self.title.set_text("SafeRoute  |  %s  |  %s" % (s.world.name, core.STRATEGY_NAMES[s.strategy]))
        view.draw_world(self.ax_map, s, self.show_risk, self.show_paths,
                        title="tick %d    fire cells: %d" % (s.t, sum(s.burning)))
        h = s.hist
        a = self.ax_cnt
        a.clear()
        if h["t"]:
            a.plot(h["t"], h["safe"], color="#1b9e4b", lw=2, label="Safe")
            a.plot(h["t"], h["inside"], color="#1f4fd8", lw=2, label="Still inside")
            a.plot(h["t"], h["dead"], color="black", lw=2, label="Casualties")
        a.set_title("People", fontsize=10, fontweight="bold")
        a.set_xlabel("tick", fontsize=8)
        if h["t"]:
            a.legend(fontsize=8, loc="center right")
        a.grid(alpha=0.3)
        a.tick_params(labelsize=8)
        a = self.ax_p
        a.clear()
        if h["t"]:
            m = h["p_hat"]
            lo = [x - 2 * sd for x, sd in zip(m, h["p_std"])]
            hi = [x + 2 * sd for x, sd in zip(m, h["p_std"])]
            a.plot(h["t"], m, color="#c2185b", lw=2, label="learned p")
            a.fill_between(h["t"], lo, hi, color="#c2185b", alpha=0.18)
        a.axhline(s.p_true, color="gray", ls="--", lw=1.3, label="true p (hidden)")
        a.set_ylim(0, 0.6)
        a.set_title("Bayesian estimate of the fire spread probability", fontsize=10, fontweight="bold")
        a.set_xlabel("tick", fontsize=8)
        a.legend(fontsize=8, loc="lower right")
        a.grid(alpha=0.3)
        a.tick_params(labelsize=8)
        a = self.ax_ms
        a.clear()
        if h["t"]:
            a.plot(h["t"], h["plan_ms"], color="#6a1b9a", lw=1.6)
        a.axhline(100, color="red", ls=":", lw=1)
        a.set_title("Planning time per tick (ms)", fontsize=10, fontweight="bold")
        a.set_xlabel("tick", fontsize=8)
        a.set_yscale("log")
        a.set_ylim(0.1, 400)
        a.grid(alpha=0.3)
        a.tick_params(labelsize=8)
        sm = s.summary()
        self.info.set_text(
            "Planner : %-20s Speed : x%d     Status : %s\n"
            "Safe %3d   Inside %3d   Casualties %3d   (of %d)      learned p = %.3f  (+/- %.3f)\n"
            "Click the map to start a fire.  Keys: SPACE play  N step  R new  M map  S strategy"
            % (PLANNER_NAMES[s.planner], SPEEDS[self.speed_i],
               "RUNNING" if self.playing else ("FINISHED" if s.finished() else "PAUSED"),
               sm["safe"], sm["inside"], sm["dead"], sm["n"], s.estimator.mean, 2 * s.estimator.std))
        if not self.headless:
            self.fig.canvas.draw_idle()

    def save(self, path, dpi=110):
        self.fig.savefig(path, dpi=dpi)


def main():
    args = sys.argv[1:]
    key = "hospital"
    for a in args:
        if a in core.MAPS:
            key = a
    app = App(key)
    plt.show()


if __name__ == "__main__":
    main()
