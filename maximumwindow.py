"""
Financial Maximum Gain Window  -  longest path in a DAG, with a GUI
===================================================================

Run:   python max_gain_gui.py          -> opens the GUI
       python max_gain_gui.py --demo   -> console demo / self-test (no GUI)

Graph model
-----------
Node = (day, stage).  stage 0 = no shares, 1 = holding (trade 1),
2 = sold trade 1, 3 = holding (trade 2), 4 = sold trade 2 ...
Every edge goes from day d to day d+1, so the graph can never contain a
loop: it is a DAG.
    WAIT : same stage,            weight 0
    BUY  : even stage -> stage+1, weight -price
    SELL : odd  stage -> stage+1, weight +price - fee
Best plan = longest path from node (0,0) to the last day.
"""

import csv
import random
import statistics
import sys
import time

NEG_INF = float("-inf")


# ======================================================================
# PART 1: DATA CLEANING
# A record is (asset, date, price, status). status is "OK" or "HALTED".
# ======================================================================
def clean_records(records):
    """Remove bad rows and count every problem. Returns (prices_by_asset, report)."""
    report = {"rows_read": 0, "missing_price": 0, "invalid_price": 0,
              "invalid_status": 0, "duplicates": 0, "rows_kept": 0}
    seen = set()
    by_asset = {}

    for asset, date, price, status in records:
        report["rows_read"] += 1

        if price is None or str(price).strip() == "":
            report["missing_price"] += 1
            continue
        try:
            price = float(price)
        except ValueError:
            report["invalid_price"] += 1
            continue
        if price != price or price in (float("inf"), float("-inf")) or price <= 0:
            report["invalid_price"] += 1          # nan, infinite, zero or negative
            continue
        if status not in ("OK", "HALTED"):
            report["invalid_status"] += 1
            continue
        if (asset, date) in seen:
            report["duplicates"] += 1             # keep the first one only
            continue

        seen.add((asset, date))
        by_asset.setdefault(asset, []).append((date, price, status == "OK"))
        report["rows_kept"] += 1

    for asset in by_asset:
        by_asset[asset].sort(key=lambda row: row[0])   # sort by date
    return by_asset, report


# ======================================================================
# PART 2: THE GRAPH ALGORITHM
# ======================================================================
def build_graph(days, max_trades, fee):
    n = len(days)
    stages = 2 * max_trades + 1
    graph = [[] for _ in range((n + 1) * stages)]

    for d in range(n):
        price = days[d][1]
        tradable = days[d][2]
        for s in range(stages):
            here = d * stages + s
            graph[here].append(((d + 1) * stages + s, 0.0, "WAIT"))
            if not tradable or s == stages - 1:
                continue                          # halted day, or no trades left
            nxt = (d + 1) * stages + s + 1
            if s % 2 == 0:
                graph[here].append((nxt, -price, "BUY"))
            else:
                graph[here].append((nxt, price - fee, "SELL"))
    return graph, stages


def longest_path(graph, stats):
    """Node numbers are already in time order, so we just walk 0,1,2,..."""
    best = [NEG_INF] * len(graph)
    parent = [None] * len(graph)
    best[0] = 0.0
    for u in range(len(graph)):
        if best[u] == NEG_INF:
            continue
        stats["nodes"] += 1
        for v, weight, action in graph[u]:
            stats["relaxations"] += 1
            if best[u] + weight > best[v]:        # relaxation step
                best[v] = best[u] + weight
                parent[v] = (u, action)
    return best, parent


def find_best_trades(days, max_trades=1, fee=0.0):
    """Returns profit, trades, stats and the graph pieces the GUI draws."""
    stats = {"nodes": 0, "relaxations": 0}
    if len(days) < 2:
        return {"profit": 0.0, "trades": [], "stats": stats,
                "graph": None, "best": None, "stages": 2 * max_trades + 1, "path": []}

    graph, stages = build_graph(days, max_trades, fee)
    best, parent = longest_path(graph, stats)

    # the plan may finish in any "no shares" stage (even); ties -> fewer trades
    n = len(days)
    end = None
    for s in range(0, stages, 2):
        node = n * stages + s
        if best[node] != NEG_INF and (end is None or best[node] > best[end]):
            end = node

    # walk back through parent pointers: full path (u, v, action) + buy/sell days
    path, actions = [], []
    node = end
    while parent[node] is not None:
        prev, action = parent[node]
        path.append((prev, node, action))
        if action != "WAIT":
            actions.append((prev // stages, action))
        node = prev
    path.reverse()
    actions.reverse()

    trades = []
    for i in range(0, len(actions), 2):
        b, s = actions[i][0], actions[i + 1][0]
        trades.append({"buy_idx": b, "sell_idx": s,
                       "buy_date": days[b][0], "buy_price": days[b][1],
                       "sell_date": days[s][0], "sell_price": days[s][1],
                       "holding_days": s - b,
                       "gain": days[s][1] - days[b][1] - fee})
    return {"profit": best[end], "trades": trades, "stats": stats,
            "graph": graph, "best": best, "stages": stages, "path": path}


# ======================================================================
# PART 3: BASELINES (to check the answer and compare speed)
# ======================================================================
def brute_force_pairs(days, fee=0.0):
    """Try every buy day / sell day pair. O(n^2)."""
    best = 0.0
    comparisons = 0
    for i in range(len(days)):
        if not days[i][2]:
            continue
        for j in range(i + 1, len(days)):
            if not days[j][2]:
                continue
            comparisons += 1
            best = max(best, days[j][1] - days[i][1] - fee)
    return best, comparisons


def exhaustive(days, max_trades, fee=0.0):
    """Try EVERY possible plan. Only for tiny inputs. Used as ground truth."""
    n = len(days)

    def solve(day, left):
        if left == 0 or day >= n:
            return 0.0
        best = solve(day + 1, left)               # skip today
        if days[day][2]:                          # or buy today, sell on a later day
            for sell in range(day + 1, n):
                if days[sell][2]:
                    gain = days[sell][1] - days[day][1] - fee
                    best = max(best, gain + solve(sell + 1, left - 1))
        return best

    return solve(0, max_trades)


# ======================================================================
# PART 4: HELPERS
# ======================================================================
def explain(name, result, fee):
    if not result["trades"]:
        return f"{name}: do nothing - no trade makes money" + (" after fees." if fee else ".")
    parts = [f"buy on {t['buy_date']} at {t['buy_price']:.2f}, sell on {t['sell_date']} "
             f"at {t['sell_price']:.2f} (gain {t['gain']:.2f}, {t['holding_days']} days)"
             for t in result["trades"]]
    return f"{name}: " + "; then ".join(parts) + "."


def make_days(prices, halted=()):
    return [(f"day{i}", float(p), i not in halted) for i, p in enumerate(prices)]


def random_days(n, rng, start=100.0):
    price, out = start, []
    for i in range(n):
        price = max(1.0, price * (1 + rng.gauss(0.0003, 0.02)))
        out.append((f"day{i}", round(price, 2), True))
    return out


def median_time(fn, repeats=5):
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def parse_price_text(text):
    """'10 12 9* 15' or '10, 12, 9h, 15' -> records. A trailing * or h marks a HALTED day."""
    tokens = [t for t in text.replace(",", " ").replace(";", " ").split() if t]
    width = max(4, len(str(len(tokens))))         # zero-padded so dates sort correctly
    records = []
    for i, tok in enumerate(tokens):
        status = "OK"
        if tok[-1] in "*hH":
            status, tok = "HALTED", tok[:-1]
        records.append(("X", f"D{i + 1:0{width}d}", tok, status))
    return records


def run_self_test(rng=None, cases=300):
    """Compare the DAG algorithm with exhaustive search on random tiny inputs."""
    rng = rng or random.Random(42)
    wrong = 0
    for _ in range(cases):
        n = rng.randint(0, 9)
        days = make_days([rng.randint(1, 20) for _ in range(n)],
                         {i for i in range(n) if rng.random() < 0.15})
        k = rng.randint(1, 3)
        fee = rng.choice([0, 0.5, 1, 3])
        if abs(find_best_trades(days, k, fee)["profit"] - exhaustive(days, k, fee)) > 1e-9:
            wrong += 1
    return wrong


# ======================================================================
# PART 5: GUI
# ======================================================================
def launch_gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    C = {"bg": "#f5f6f8", "panel": "#ffffff", "ink": "#1f2937", "muted": "#6b7280",
         "wait": "#c4c9d2", "buy": "#16a34a", "sell": "#dc2626", "path": "#2563eb",
         "node": "#e0e7ff", "node_dead": "#eceef2", "node_path": "#fde68a",
         "halt": "#b91c1c", "grid": "#e5e7eb"}
    MAX_COLS = 40                                  # draw at most this many day-columns

    class App(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title("Maximum Gain Window - Longest Path in a DAG")
            self.geometry("1280x780")
            self.configure(bg=C["bg"])
            self.days, self.result, self.fee, self.k = [], None, 0.0, 1
            self.loaded_days = {}                  # asset -> days (from CSV)
            self.loaded_text = None
            self.anim_job = None
            self._build_ui()
            self.price_var.set("7 1 5 3 6 4 9 2")
            self.solve()

        # ------------------------------------------------------ UI layout
        def _build_ui(self):
            style = ttk.Style(self)
            style.configure("TLabel", background=C["bg"], foreground=C["ink"])
            style.configure("TFrame", background=C["bg"])
            style.configure("H.TLabel", font=("Segoe UI", 11, "bold"))

            self.status = tk.StringVar(value="Hover a node in the DAG to see its best value.")
            ttk.Label(self, textvariable=self.status, foreground=C["muted"]).pack(side="bottom", anchor="w", padx=10, pady=2)

            left = ttk.Frame(self, padding=10)
            left.pack(side="left", fill="y")
            right = ttk.Frame(self, padding=(0, 10, 10, 10))
            right.pack(side="left", fill="both", expand=True)

            ttk.Label(left, text="Prices (one per day)", style="H.TLabel").pack(anchor="w")
            ttk.Label(left, text="Separate with space/comma. Add * for a halted day,\n"
                                 "e.g.  7 1 5 3* 6 4 9 2", foreground=C["muted"]).pack(anchor="w")
            self.price_var = tk.StringVar()
            self.price_box = tk.Text(left, width=38, height=6, wrap="word", relief="solid", bd=1)
            self.price_box.pack(fill="x", pady=(4, 8))
            self.price_var.trace_add("write", lambda *a: self._sync_box())
            self.price_box.bind("<<Modified>>", self._box_modified)

            row = ttk.Frame(left)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text="Max trades").grid(row=0, column=0, sticky="w")
            self.k_var = tk.IntVar(value=2)
            ttk.Spinbox(row, from_=1, to=6, width=5, textvariable=self.k_var).grid(row=0, column=1, padx=8)
            ttk.Label(row, text="Fee / trade").grid(row=0, column=2, sticky="w")
            self.fee_var = tk.StringVar(value="0")
            ttk.Entry(row, width=7, textvariable=self.fee_var).grid(row=0, column=3, padx=8)

            btns = ttk.Frame(left)
            btns.pack(fill="x", pady=8)
            ttk.Button(btns, text="Solve", command=self.solve).grid(row=0, column=0, padx=2, pady=2, sticky="ew")
            ttk.Button(btns, text="Animate DP", command=self.animate).grid(row=0, column=1, padx=2, pady=2, sticky="ew")
            ttk.Button(btns, text="Random (30 days)", command=self.randomize).grid(row=1, column=0, padx=2, pady=2, sticky="ew")
            ttk.Button(btns, text="Load CSV...", command=self.load_csv).grid(row=1, column=1, padx=2, pady=2, sticky="ew")
            btns.columnconfigure((0, 1), weight=1)

            self.asset_var = tk.StringVar()
            self.asset_box = ttk.Combobox(left, textvariable=self.asset_var, state="readonly", width=20)
            self.asset_box.bind("<<ComboboxSelected>>", lambda e: self.pick_asset())

            ttk.Label(left, text="Result", style="H.TLabel").pack(anchor="w", pady=(10, 2))
            self.out = tk.Text(left, width=38, height=22, wrap="word", relief="solid", bd=1,
                               bg=C["panel"], state="disabled", font=("Consolas", 10))
            self.out.pack(fill="both", expand=True)

            self.nb = ttk.Notebook(right)
            self.nb.pack(fill="both", expand=True)

            dag_tab = ttk.Frame(self.nb)
            self.nb.add(dag_tab, text="DAG graph")
            self.dag = tk.Canvas(dag_tab, bg=C["panel"], highlightthickness=0)
            hs = ttk.Scrollbar(dag_tab, orient="horizontal", command=self.dag.xview)
            vs = ttk.Scrollbar(dag_tab, orient="vertical", command=self.dag.yview)
            self.dag.configure(xscrollcommand=hs.set, yscrollcommand=vs.set)
            hs.pack(side="bottom", fill="x")
            vs.pack(side="right", fill="y")
            self.dag.pack(fill="both", expand=True)
            self.dag.bind("<MouseWheel>", lambda e: self.dag.xview_scroll(-1 * (e.delta // 120), "units"))

            chart_tab = ttk.Frame(self.nb)
            self.nb.add(chart_tab, text="Price chart")
            self.chart = tk.Canvas(chart_tab, bg=C["panel"], highlightthickness=0)
            self.chart.pack(fill="both", expand=True)
            self.chart.bind("<Configure>", lambda e: self.draw_chart())

            test_tab = ttk.Frame(self.nb)
            self.nb.add(test_tab, text="Tests & speed")
            bar = ttk.Frame(test_tab, padding=6)
            bar.pack(fill="x")
            ttk.Button(bar, text="Correctness test (300 random cases)", command=self.do_selftest).pack(side="left", padx=4)
            ttk.Button(bar, text="Speed: graph vs brute force", command=self.do_speed).pack(side="left", padx=4)
            ttk.Button(bar, text="Stress: 200,000 days", command=self.do_stress).pack(side="left", padx=4)
            self.log = tk.Text(test_tab, font=("Consolas", 10), relief="flat", bg=C["panel"], state="disabled")
            self.log.pack(fill="both", expand=True, padx=6, pady=6)

        # price_var <-> text box plumbing (Text has no textvariable)
        def _sync_box(self):
            self.price_box.delete("1.0", "end")
            self.price_box.insert("1.0", self.price_var.get())
            self.price_box.edit_modified(False)

        def _box_modified(self, _e):
            self.price_box.edit_modified(False)

        def _write(self, widget, text, append=False):
            widget.configure(state="normal")
            if not append:
                widget.delete("1.0", "end")
            widget.insert("end", text)
            widget.configure(state="disabled")
            widget.see("end")
            widget.update_idletasks()

        # ------------------------------------------------------ actions
        def randomize(self):
            rng = random.Random()
            prices = [round(d[1], 1) for d in random_days(30, rng)]
            self.loaded_text = None
            self.price_var.set(" ".join(str(p) for p in prices))
            self.solve()

        def load_csv(self):
            path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("All", "*.*")])
            if not path:
                return
            try:
                with open(path, newline="", encoding="utf-8") as f:
                    rows = [tuple((r + ["", "", "", "OK"])[:4]) for r in csv.reader(f) if r]
            except OSError as e:
                messagebox.showerror("Cannot open file", str(e))
                return
            if rows and str(rows[0][0]).strip().lower() == "asset":
                rows = rows[1:]                    # header row
            rows = [(a, d, p, s.strip() or "OK") for a, d, p, s in rows]
            by_asset, report = clean_records(rows)
            if not by_asset:
                messagebox.showwarning("No usable rows", f"Cleaning report: {report}")
                return
            self.loaded_days = by_asset
            self.asset_box["values"] = sorted(by_asset)
            self.asset_box.pack(anchor="w", pady=(0, 4), after=self.price_box)
            self.asset_var.set(sorted(by_asset)[0])
            self._cleaning_report = report
            self.pick_asset()

        def pick_asset(self):
            days = self.loaded_days[self.asset_var.get()]
            text = " ".join(f"{p:g}" + ("" if ok else "*") for _, p, ok in days)
            self.price_var.set(text)
            self.loaded_text = text
            self.solve()

        def _get_days(self):
            text = self.price_box.get("1.0", "end").strip()
            if self.loaded_text is not None and text == self.loaded_text:
                return self.loaded_days[self.asset_var.get()], getattr(self, "_cleaning_report", None)
            data, report = clean_records(parse_price_text(text))
            return data.get("X", []), report

        def solve(self):
            self._stop_anim()
            try:
                self.fee = float(self.fee_var.get() or 0)
                self.k = int(self.k_var.get())
                if self.k < 1 or self.fee < 0:
                    raise ValueError
            except (ValueError, tk.TclError):
                messagebox.showerror("Bad input", "Max trades must be a whole number >= 1\nand fee must be a number >= 0.")
                return
            self.days, report = self._get_days()
            self.result = find_best_trades(self.days, self.k, self.fee)
            self.show_result(report)
            self.draw_dag()
            self.draw_chart()

        def show_result(self, report):
            r, d = self.result, self.days
            lines = []
            if report:
                bad = {k: v for k, v in report.items() if k not in ("rows_read", "rows_kept") and v}
                lines.append(f"Rows read {report['rows_read']}, kept {report['rows_kept']}")
                if bad:
                    lines.append("Removed: " + ", ".join(f"{k}={v}" for k, v in bad.items()))
            if len(d) < 2:
                lines.append("\nNeed at least 2 valid days.")
            else:
                lines.append(f"Days: {len(d)}   Max trades: {self.k}   Fee: {self.fee:g}")
                lines.append(f"\nMAX PROFIT: {r['profit']:.2f}\n")
                if not r["trades"]:
                    lines.append("Best plan: do nothing\n(no trade makes money" + (" after fees)" if self.fee else ")"))
                for i, t in enumerate(r["trades"], 1):
                    lines.append(f"Trade {i}\n  buy  {t['buy_date']} @ {t['buy_price']:.2f}\n"
                                 f"  sell {t['sell_date']} @ {t['sell_price']:.2f}\n"
                                 f"  gain {t['gain']:.2f}  ({t['holding_days']} days)")
                if len(d) <= 3000:
                    bf, _ = brute_force_pairs(d, self.fee)
                    if self.k == 1:
                        lines.append(f"\nBrute-force check: {bf:.2f}  " +
                                     ("OK" if abs(bf - r["profit"]) < 1e-9 else "MISMATCH"))
                nodes = (len(d) + 1) * r["stages"]
                lines.append(f"\nGraph: {nodes} nodes, {r['stats']['relaxations']} edge relaxations")
            self._write(self.out, "\n".join(lines))

        # ------------------------------------------------------ DAG drawing
        def draw_dag(self, upto=None):
            cv = self.dag
            cv.delete("all")
            r, days = self.result, self.days
            if not r or r["graph"] is None:
                cv.create_text(40, 40, anchor="w", fill=C["muted"], text="Enter at least 2 valid prices.")
                return
            graph, best, stages = r["graph"], r["best"], r["stages"]
            n = len(days)
            cols = min(n, MAX_COLS)
            if upto is None:
                upto = cols
            final = upto >= cols
            DX, DY, LM, TM, R = 86, 78, 170, 78, 15
            pos = lambda d, s: (LM + d * DX, TM + (stages - 1 - s) * DY)   # stage 0 at the bottom
            path_edges = {(u, v) for u, v, _ in r["path"]} if final else set()
            path_nodes = {u for u, v, _ in r["path"]} | {v for u, v, _ in r["path"]} if final else set()
            label_all = cols <= 12

            cv.configure(scrollregion=(0, 0, LM + (cols + 1) * DX, TM + stages * DY + 60))

            # row labels + faint guide lines
            for s in range(stages):
                y = pos(0, s)[1]
                name = "S0  no shares" if s == 0 else (
                    f"S{s}  holding (trade {(s + 1) // 2})" if s % 2 else f"S{s}  sold {s // 2} trade(s)")
                cv.create_line(LM - 20, y, LM + cols * DX + 20, y, fill=C["grid"])
                cv.create_text(12, y, anchor="w", text=name, fill=C["ink"], font=("Segoe UI", 9, "bold"))

            # column headers
            for d in range(cols + 1):
                x = pos(d, 0)[0]
                if d < n:
                    ok = days[d][2]
                    cv.create_text(x, 14, text=str(days[d][0]), font=("Segoe UI", 9, "bold"),
                                   fill=C["ink"] if ok else C["halt"])
                    cv.create_text(x, 32, text=f"{days[d][1]:g}" + ("" if ok else "  HALTED"),
                                   font=("Segoe UI", 9), fill=C["muted"] if ok else C["halt"])
                else:
                    cv.create_text(x, 14, text="end", font=("Segoe UI", 9, "bold"), fill=C["muted"])

            # edges (normal first, optimal path on top)
            def edge(u, v, action, w, on_path, reachable):
                d1, s1 = divmod(u, stages)
                d2, s2 = divmod(v, stages)
                (x1, y1), (x2, y2) = pos(d1, s1), pos(d2, s2)
                col = {"WAIT": C["wait"], "BUY": C["buy"], "SELL": C["sell"]}[action]
                if on_path:
                    cv.create_line(x1, y1, x2, y2, fill=C["path"], width=6, capstyle="round")
                cv.create_line(x1, y1, x2, y2, fill=col, width=2 if reachable else 1,
                               arrow="last", arrowshape=(9, 11, 4),
                               dash=() if reachable else (3, 3))
                if action != "WAIT" and (on_path or label_all):
                    cv.create_text((x1 + x2) / 2, (y1 + y2) / 2 - 8, text=f"{w:+.4g}",
                                   font=("Segoe UI", 8, "bold"), fill=col)

            for on_path_pass in (False, True):
                for d in range(min(upto, cols)):
                    for s in range(stages):
                        u = d * stages + s
                        reach = best[u] != NEG_INF
                        for v, w, a in graph[u]:
                            if ((u, v) in path_edges) == on_path_pass:
                                edge(u, v, a, w, on_path_pass, reach)

            # nodes with their best (longest-path) value underneath
            for d in range(min(upto, cols) + 1):
                for s in range(stages):
                    u = d * stages + s
                    x, y = pos(d, s)
                    reach = best[u] != NEG_INF
                    fill = C["node_path"] if u in path_nodes else (C["node"] if reach else C["node_dead"])
                    item = cv.create_oval(x - R, y - R, x + R, y + R, fill=fill,
                                          outline=C["path"] if u in path_nodes else C["muted"],
                                          width=2 if u in path_nodes else 1)
                    cv.create_text(x, y, text=f"{d},{s}", font=("Segoe UI", 7), fill=C["ink"])
                    cv.create_text(x, y + R + 9, text=f"{best[u]:.4g}" if reach else "-inf",
                                   font=("Segoe UI", 8), fill=C["ink"] if reach else C["muted"])
                    tip = (f"node (day {d}, stage {s}):  best = {best[u]:.4f}" if reach else
                           f"node (day {d}, stage {s}):  unreachable")
                    cv.tag_bind(item, "<Enter>", lambda e, t=tip: self.status.set(t))

            # legend
            lx, ly = LM + 10, TM + stages * DY + 15
            for i, (name, col) in enumerate([("WAIT (0)", C["wait"]), ("BUY (-price)", C["buy"]),
                                             ("SELL (+price - fee)", C["sell"]), ("optimal path", C["path"])]):
                cv.create_line(lx + i * 170, ly, lx + i * 170 + 30, ly, fill=col, width=4 if i == 3 else 3)
                cv.create_text(lx + i * 170 + 36, ly, anchor="w", text=name, font=("Segoe UI", 9))
            if n > MAX_COLS:
                cv.create_text(LM, ly + 24, anchor="w", fill=C["halt"],
                               text=f"Showing the first {MAX_COLS} of {n} days only (the answer uses all of them).")
            cv.create_text(LM, ly + (46 if n > MAX_COLS else 24), anchor="w", fill=C["muted"], font=("Segoe UI", 9),
                           text="Number under each node = best profit of any path reaching it. Dashed = unreachable.")

        def animate(self):
            """Reveal the DAG one day at a time (the order the algorithm relaxes edges)."""
            self.solve()
            if not self.result or self.result["graph"] is None:
                return
            self.nb.select(0)
            cols = min(len(self.days), MAX_COLS)
            self._step = 0

            def tick():
                self._step += 1
                self.draw_dag(upto=self._step)
                if self._step < cols:
                    self.anim_job = self.after(450, tick)
                else:
                    self.anim_job = None
            tick()

        def _stop_anim(self):
            if self.anim_job:
                self.after_cancel(self.anim_job)
                self.anim_job = None

        # ------------------------------------------------------ price chart
        def draw_chart(self):
            cv = self.chart
            cv.delete("all")
            d, r = self.days, self.result
            if len(d) < 2:
                return
            W, H = max(cv.winfo_width(), 400), max(cv.winfo_height(), 300)
            L, Rr, T, B = 60, 30, 30, 40
            prices = [p for _, p, _ in d]
            lo, hi = min(prices), max(prices)
            span = (hi - lo) or 1.0
            X = lambda i: L + (W - L - Rr) * i / (len(d) - 1)
            Y = lambda p: T + (H - T - B) * (1 - (p - lo) / span)

            for g in range(5):                                   # horizontal grid + labels
                v = lo + span * g / 4
                cv.create_line(L, Y(v), W - Rr, Y(v), fill=C["grid"])
                cv.create_text(L - 6, Y(v), anchor="e", text=f"{v:.4g}", fill=C["muted"], font=("Segoe UI", 9))

            for t in r["trades"]:                                # shaded holding periods
                cv.create_rectangle(X(t["buy_idx"]), T, X(t["sell_idx"]), H - B,
                                    fill="#dbeafe", outline="")
            cv.create_line(*[c for i, p in enumerate(prices) for c in (X(i), Y(p))],
                           fill=C["ink"], width=2)
            step = max(1, len(d) // 40)
            for i, (name, p, ok) in enumerate(d):
                if i % step == 0 or not ok:
                    cv.create_oval(X(i) - 3, Y(p) - 3, X(i) + 3, Y(p) + 3,
                                   fill=C["ink"] if ok else C["panel"],
                                   outline=C["ink"] if ok else C["halt"], width=2)
            for i, t in enumerate(r["trades"], 1):
                bx, by, sx, sy = X(t["buy_idx"]), Y(t["buy_price"]), X(t["sell_idx"]), Y(t["sell_price"])
                cv.create_polygon(bx, by - 4, bx - 8, by + 10, bx + 8, by + 10, fill=C["buy"], outline="")
                cv.create_polygon(sx, sy + 4, sx - 8, sy - 10, sx + 8, sy - 10, fill=C["sell"], outline="")
                cv.create_text(bx, by + 22, text=f"BUY {i}", fill=C["buy"], font=("Segoe UI", 9, "bold"))
                cv.create_text(sx, sy - 22, text=f"SELL {i}", fill=C["sell"], font=("Segoe UI", 9, "bold"))
            cv.create_text(L, 12, anchor="w", font=("Segoe UI", 11, "bold"), fill=C["ink"],
                           text=f"Price over time   |   max profit {r['profit']:.2f}")
            cv.create_text(W - Rr, H - 14, anchor="e", fill=C["muted"], font=("Segoe UI", 9),
                           text="hollow red dot = halted day (cannot trade)   |   blue band = holding shares")
            cv.create_text(L, H - 14, anchor="w", text=f"{d[0][0]}", fill=C["muted"], font=("Segoe UI", 9))
            cv.create_text(L + (W - L - Rr) / 2, H - 14, text="days ->", fill=C["muted"], font=("Segoe UI", 9))

        # ------------------------------------------------------ tests tab
        def do_selftest(self):
            self.nb.select(2)
            self._write(self.log, "Running 300 random cases against exhaustive search...\n")
            wrong = run_self_test()
            self._write(self.log, f"mismatches: {wrong}  "
                                  f"({'PASS - algorithm matches ground truth' if wrong == 0 else 'FAIL'})\n", True)

        def do_speed(self):
            self.nb.select(2)
            rng = random.Random(1)
            self._write(self.log, f"{'days':>6} | {'graph ms':>9} | {'brute ms':>9} | {'relax':>8} | {'compares':>9} | same?\n")
            for n in (100, 500, 1000, 2000):
                days = random_days(n, rng)
                tg = median_time(lambda: find_best_trades(days, 1, 0), 3)
                tb = median_time(lambda: brute_force_pairs(days, 0), 3)
                a = find_best_trades(days, 1, 0)
                b, comps = brute_force_pairs(days, 0)
                self._write(self.log, f"{n:6d} | {tg*1000:9.2f} | {tb*1000:9.2f} | {a['stats']['relaxations']:8d} | "
                                      f"{comps:9d} | {abs(a['profit'] - b) < 1e-9}\n", True)
            self._write(self.log, "\nGraph work grows linearly (O(n*k)); brute force grows as n^2.\n", True)

        def do_stress(self):
            self.nb.select(2)
            self._write(self.log, "Building a 200,000-day graph (2 trades, fee 0.5)... please wait\n")
            big = random_days(200000, random.Random(7))
            t = time.perf_counter()
            r = find_best_trades(big, 2, 0.5)
            self._write(self.log, f"profit = {r['profit']:.2f}   time = {time.perf_counter() - t:.2f} s   "
                                  f"relaxations = {r['stats']['relaxations']}\n", True)

    App().mainloop()


# ======================================================================
# PART 6: CONSOLE DEMO (original checks, no GUI needed)
# ======================================================================
def run_demo():
    rng = random.Random(42)
    small = make_days([7, 1, 5, 3, 6, 4, 9, 2])
    print(explain("1 trade ", find_best_trades(small, 1), 0))
    print(explain("2 trades", find_best_trades(small, 2), 0))
    print("Brute force:", brute_force_pairs(small)[0], "| Exhaustive(2):", exhaustive(small, 2))

    dirty = [("X", "2026-02-01", "10", "OK"), ("X", "2026-02-02", "", "OK"),
             ("X", "2026-02-03", "abc", "OK"), ("X", "2026-02-04", "-5", "OK"),
             ("X", "2026-02-05", "15", "OK"), ("X", "2026-02-05", "99", "OK"),
             ("X", "2026-02-06", "13", "WEIRD"), ("X", "2026-01-31", "8", "OK"),
             ("X", "2026-02-07", "20", "OK")]
    data, report = clean_records(dirty)
    print("Cleaning report:", report)
    print(explain("X", find_best_trades(data["X"]), 0))

    for name, days, k, fee in [("empty", [], 1, 0), ("single day", make_days([5]), 1, 0),
                               ("always falling", make_days([9, 8, 7, 6, 5]), 1, 0),
                               ("all equal", make_days([5, 5, 5, 5]), 1, 0),
                               ("fee > gain", make_days([1, 2]), 1, 1.5),
                               ("best day halted", make_days([5, 1, 4, 10, 6], halted={3}), 1, 0),
                               ("extreme values", make_days([1e-9, 1e12]), 1, 0)]:
        r = find_best_trades(days, k, fee)
        print(f"  {name:16s} profit={r['profit']:.4g} trades={len(r['trades'])}")

    print("Random vs exhaustive mismatches:", run_self_test(rng), "(0 = correct)")


if __name__ == "__main__":
    if "--demo" in sys.argv:
        run_demo()
    else:
        try:
            launch_gui()
        except Exception as e:                      # no display / no tkinter
            if e.__class__.__name__ == "TclError" or isinstance(e, ImportError):
                print(f"GUI unavailable ({e}). Running console demo instead.\n")
                run_demo()
            else:
                raise
