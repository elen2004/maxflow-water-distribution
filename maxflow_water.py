"""
Maximum Flow in a Water Distribution Network
Advanced Algorithmics - M1 - French University in Armenia
Author: Elen Janoyan

Algorithms: Ford-Fulkerson (DFS), Edmonds-Karp (BFS), Dinic (level graph +
blocking flow). Optional extensions (flags): capacity scaling, multi-sink.
Also: validation (agreement, capacity bounds, conservation, max-flow = min-cut),
SVG visualization, multi-source/multi-sink extension, and a benchmark.

Only the Python 3 standard library is used.

Usage examples:
    python maxflow_water.py                      # sample network + benchmark
    python maxflow_water.py --no-bench           # sample network only
    python maxflow_water.py --multi-sink         # both districts as sinks
    python maxflow_water.py --scaling            # also run capacity scaling
    python maxflow_water.py --set "Central plant" "South district" 6
"""

import argparse
import random
import sys
import time
from collections import deque, defaultdict

sys.setrecursionlimit(10000)  # recursive Dinic DFS on deeper graphs

SOURCE = "Reservoir"
SINK = "South district"

# (from, to, capacity in m^3/h) - Table 1 of the report
SAMPLE_PIPES = [
    ("Reservoir", "North junction", 12),
    ("Reservoir", "South junction", 10),
    ("North junction", "Central plant", 8),
    ("North junction", "East junction", 5),
    ("South junction", "Central plant", 7),
    ("South junction", "East junction", 8),
    ("Central plant", "North district", 9),
    ("Central plant", "South district", 4),
    ("East junction", "North district", 3),
    ("East junction", "South district", 10),
]


# --------------------------------------------------------------------------
# Residual network
# --------------------------------------------------------------------------
class Network:
    """Directed graph stored as adjacency lists + residual capacities."""

    def __init__(self, edges):
        self.edges = list(edges)               # original (u, v, c)
        self.original = {}                     # (u, v) -> capacity
        self.cap = defaultdict(int)            # residual capacity
        self.adj = defaultdict(list)           # includes reverse edges
        self.nodes = []
        for u, v, c in self.edges:
            if c < 0:
                raise ValueError(f"negative capacity on {u}->{v}")
            for x in (u, v):
                if x not in self.adj:
                    self.adj[x] = []
                    self.nodes.append(x)
            if (u, v) not in self.original:
                self.adj[u].append(v)
                self.adj[v].append(u)          # reverse residual edge
                self.original[(u, v)] = 0
            self.original[(u, v)] += c
            self.cap[(u, v)] += c

    def copy(self):
        return Network(self.edges)

    def edge_flows(self):
        """Flow on each original edge = capacity - residual capacity."""
        flows = {}
        for (u, v), c in self.original.items():
            back = self.original.get((v, u), 0)
            flows[(u, v)] = max(0, min(c, c - self.cap[(u, v)] + back))
        return flows


# --------------------------------------------------------------------------
# Algorithms. Each returns (flow value, residual network after the run).
# --------------------------------------------------------------------------
def ford_fulkerson(base, source, sink):
    """Any augmenting path, found by DFS. O(E * F) for integer capacities."""
    net = base.copy()
    flow = 0

    def augment(path, amount):
        nonlocal flow
        for u, v in zip(path, path[1:]):
            net.cap[(u, v)] -= amount
            net.cap[(v, u)] += amount
        flow += amount

    while True:
        # iterative DFS for a residual source -> sink path
        parent = {source: None}
        stack = [source]
        while stack and sink not in parent:
            u = stack.pop()
            for v in net.adj[u]:
                if v not in parent and net.cap[(u, v)] > 0:
                    parent[v] = u
                    stack.append(v)
        if sink not in parent:
            break
        path = _path_from_parent(parent, sink)
        augment(path, _bottleneck(net, path))
    return flow, net


def edmonds_karp(base, source, sink):
    """Shortest (fewest edges) augmenting path via BFS. O(V * E^2)."""
    net = base.copy()
    flow = 0

    def augment(path, amount):
        nonlocal flow
        for u, v in zip(path, path[1:]):
            net.cap[(u, v)] -= amount
            net.cap[(v, u)] += amount
        flow += amount

    while True:
        parent = {source: None}
        q = deque([source])
        while q and sink not in parent:
            u = q.popleft()
            for v in net.adj[u]:
                if v not in parent and net.cap[(u, v)] > 0:
                    parent[v] = u
                    q.append(v)
        if sink not in parent:
            break
        path = _path_from_parent(parent, sink)
        augment(path, _bottleneck(net, path))
    return flow, net


def dinic(base, source, sink):
    """BFS level graph + DFS blocking flow with current-edge pointers. O(V^2 E)."""
    net = base.copy()
    flow = 0

    while True:
        # 1) BFS: distance levels from the source in the residual graph
        level = {source: 0}
        q = deque([source])
        while q:
            u = q.popleft()
            for v in net.adj[u]:
                if v not in level and net.cap[(u, v)] > 0:
                    level[v] = level[u] + 1
                    q.append(v)
        if sink not in level:
            break

        # 2) DFS: blocking flow along level-increasing edges only
        ptr = {u: 0 for u in net.adj}          # current-edge pointers

        def dfs(u, pushed):
            if u == sink:
                return pushed
            while ptr[u] < len(net.adj[u]):
                v = net.adj[u][ptr[u]]
                if level.get(v) == level[u] + 1 and net.cap[(u, v)] > 0:
                    sent = dfs(v, min(pushed, net.cap[(u, v)]))
                    if sent > 0:
                        net.cap[(u, v)] -= sent
                        net.cap[(v, u)] += sent
                        return sent
                ptr[u] += 1                    # edge exhausted, skip forever
            return 0

        while True:
            sent = dfs(source, float("inf"))
            if sent == 0:
                break
            flow += sent
    return flow, net


def capacity_scaling(base, source, sink):
    """Extension: augment only along edges with residual >= delta,
    then halve delta. O(E^2 log U) for max capacity U."""
    net = base.copy()
    flow = 0
    max_cap = max(net.original.values(), default=0)
    delta = 1
    while delta * 2 <= max_cap:
        delta *= 2

    while delta >= 1:
        while True:
            parent = {source: None}
            q = deque([source])
            while q and sink not in parent:
                u = q.popleft()
                for v in net.adj[u]:
                    if v not in parent and net.cap[(u, v)] >= delta:
                        parent[v] = u
                        q.append(v)
            if sink not in parent:
                break
            path = _path_from_parent(parent, sink)
            amount = _bottleneck(net, path)
            for u, v in zip(path, path[1:]):
                net.cap[(u, v)] -= amount
                net.cap[(v, u)] += amount
            flow += amount
        delta //= 2
    return flow, net


ALGORITHMS = {
    "Ford-Fulkerson": ford_fulkerson,
    "Edmonds-Karp": edmonds_karp,
    "Dinic": dinic,
}

# Optional extension, enabled with --scaling (not part of the main comparison)
EXTENSIONS = {"Capacity scaling": capacity_scaling}


def _path_from_parent(parent, sink):
    path = [sink]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]


def _bottleneck(net, path):
    return min(net.cap[(u, v)] for u, v in zip(path, path[1:]))


# --------------------------------------------------------------------------
# Minimum cut and validation
# --------------------------------------------------------------------------
def min_cut(net, source):
    """Source side = vertices reachable from source in the final residual
    graph. Cut edges = original edges leaving that set."""
    reach = {source}
    q = deque([source])
    while q:
        u = q.popleft()
        for v in net.adj[u]:
            if v not in reach and net.cap[(u, v)] > 0:
                reach.add(v)
                q.append(v)
    cut_edges = [(u, v) for (u, v) in net.original
                 if u in reach and v not in reach]
    capacity = sum(net.original[e] for e in cut_edges)
    return reach, cut_edges, capacity


def validate(net, value, source, sink):
    flows = net.edge_flows()
    # capacity bounds: 0 <= f(u,v) <= c(u,v)
    for e, f in flows.items():
        assert 0 <= f <= net.original[e], f"capacity violated on {e}"
    # flow conservation at every intermediate vertex
    for x in net.nodes:
        if x in (source, sink):
            continue
        inflow = sum(f for (u, v), f in flows.items() if v == x)
        outflow = sum(f for (u, v), f in flows.items() if u == x)
        assert inflow == outflow, f"conservation violated at {x}"
    # value leaving the source equals the reported value
    out_s = sum(f for (u, v), f in flows.items() if u == source)
    in_s = sum(f for (u, v), f in flows.items() if v == source)
    assert out_s - in_s == value, "source outflow != flow value"
    return flows


# --------------------------------------------------------------------------
# Multi-source / multi-sink extension
# --------------------------------------------------------------------------
def with_super_terminals(edges, sources, sinks):
    """sources/sinks: dict name -> limit (None = unlimited).
    Returns new edge list with 'Super source' and 'Super sink'."""
    big = 10**9  # "unlimited"
    new = list(edges)
    for s, limit in sources.items():
        new.append(("Super source", s, big if limit is None else limit))
    for t, limit in sinks.items():
        new.append((t, "Super sink", big if limit is None else limit))
    return new


# --------------------------------------------------------------------------
# SVG visualization (no external libraries)
# --------------------------------------------------------------------------
LAYOUT = {
    "Super source": (70, 260),
    "Reservoir": (240, 260),
    "North junction": (420, 130),
    "South junction": (420, 390),
    "Central plant": (630, 130),
    "East junction": (630, 390),
    "North district": (850, 130),
    "South district": (850, 390),
    "Super sink": (1020, 260),
}


def _auto_layout(nodes, source):
    """Fallback layout: columns by BFS depth from the source."""
    depth = {source: 0}
    q = deque([source])
    order = defaultdict(list)
    while q:
        u = q.popleft()
        order[depth[u]].append(u)
    pos = {}
    cols = defaultdict(list)
    for n in nodes:
        cols[depth.get(n, 1)].append(n)
    for d, col in cols.items():
        for i, n in enumerate(col):
            pos[n] = (120 + 200 * d, 100 + 120 * i)
    return pos


def write_svg(net, flows, cut_edges, value, path, title):
    pos = {n: LAYOUT[n] for n in net.nodes if n in LAYOUT}
    if len(pos) != len(net.nodes):
        pos = _auto_layout(net.nodes, net.nodes[0])
    width = max(x for x, _ in pos.values()) + 140
    height = max(y for _, y in pos.values()) + 110
    cut = set(cut_edges)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" font-family="Arial, sans-serif">',
        '<defs>',
        '<marker id="a" viewBox="0 0 10 10" refX="10" refY="5" '
        'markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto">'
        '<path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker>',
        '<marker id="g" viewBox="0 0 10 10" refX="10" refY="5" '
        'markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto">'
        '<path d="M0,0 L10,5 L0,10 z" fill="#1a8a3a"/></marker>',
        '</defs>',
        f'<rect width="100%" height="100%" fill="white"/>',
        f'<text x="20" y="32" font-size="18" font-weight="bold">{title}'
        f' - max flow = {value} m&#179;/h</text>',
    ]
    r = 46
    for (u, v), c in net.original.items():
        (x1, y1), (x2, y2) = pos[u], pos[v]
        dx, dy = x2 - x1, y2 - y1
        d = (dx * dx + dy * dy) ** 0.5 or 1
        sx, sy = x1 + dx / d * r, y1 + dy / d * r
        ex, ey = x2 - dx / d * r, y2 - dy / d * r
        f = flows.get((u, v), 0)
        color, marker = ("#1a8a3a", "g") if f > 0 else ("#999", "a")
        width_px = 2 + 4 * f / max(c, 1) if f > 0 else 1.5
        dash = ' stroke-dasharray="7,4"' if (u, v) in cut else ""
        out.append(f'<line x1="{sx:.0f}" y1="{sy:.0f}" x2="{ex:.0f}" '
                   f'y2="{ey:.0f}" stroke="{color}" stroke-width="{width_px:.1f}"'
                   f'{dash} marker-end="url(#{marker})"/>')
        t = 0.5 if abs(dy) < 1 or u == "Super source" or v == "Super sink" else 0.3
        mx, my = sx + (ex - sx) * t, sy + (ey - sy) * t
        label = f"{f}/{c}" if c < 10**6 else f"{f}/∞"
        lab_color = "#c0392b" if (u, v) in cut else "#222"
        out.append(f'<rect x="{mx-22:.0f}" y="{my-11:.0f}" width="44" '
                   f'height="20" rx="4" fill="white" stroke="#ddd"/>')
        out.append(f'<text x="{mx:.0f}" y="{my+4:.0f}" font-size="13" '
                   f'text-anchor="middle" fill="{lab_color}">{label}</text>')
    for n, (x, y) in pos.items():
        fill = "#d6eaf8"
        if n in (SOURCE, "Super source"):
            fill = "#aed6f1"
        if n in (SINK, "Super sink") or "district" in n:
            fill = "#d5f5e3"
        out.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" '
                   f'stroke="#2c3e50" stroke-width="1.5"/>')
        words = n.split()
        for i, w in enumerate(words):
            yy = y + 5 + (i - (len(words) - 1) / 2) * 15
            out.append(f'<text x="{x}" y="{yy:.0f}" font-size="12" '
                       f'text-anchor="middle">{w}</text>')
    out.append(f'<text x="20" y="{height-20}" font-size="12" fill="#444">'
               'Labels: flow/capacity (m&#179;/h). Green = carries flow. '
               'Red dashed = minimum-cut edge.</text>')
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))


# --------------------------------------------------------------------------
# Running one instance end to end
# --------------------------------------------------------------------------
def solve_and_report(edges, source, sink, svg_path, title, algos=ALGORITHMS):
    base = Network(edges)
    answers, final = {}, {}
    for name, algo in algos.items():
        value, net = algo(base, source, sink)
        validate(net, value, source, sink)
        answers[name] = value
        final[name] = net
        print(f"{name}: {value} m^3/h")

    net = final["Dinic"]
    side, cut_edges, cut = min_cut(net, source)
    value = answers["Dinic"]

    # validation checks (same as in the report)
    assert len(set(answers.values())) == 1, "algorithms disagree"
    assert cut == value, "max flow != min cut"
    print(f"Minimum-cut capacity: {cut} m^3/h")
    print("All checks passed: agreement, capacity bounds, conservation, "
          "max flow = min cut.\n")

    flows = net.edge_flows()
    print(f"{'From':<16}{'To':<16}{'Flow':>6}{'Cap':>6}")
    for (u, v), c in net.original.items():
        cap = "inf" if c > 10**6 else c
        mark = "  <- cut" if (u, v) in cut_edges else ""
        print(f"{u:<16}{v:<16}{flows[(u, v)]:>6}{cap:>6}{mark}")
    print("\nSource side of the cut:", ", ".join(sorted(side)))
    write_svg(net, flows, cut_edges, value, svg_path, title)
    print(f"Visualization written to {svg_path}\n")
    return value


# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------
def random_sparse_dag(n, m, rng, max_cap=10):
    """Vertices 0..n-1, source 0, sink n-1. A backbone path 0->1->...->n-1
    guarantees connectivity; remaining edges go forward (u < v), so the
    graph is acyclic."""
    edges = {}
    for i in range(n - 1):
        edges[(i, i + 1)] = rng.randint(1, max_cap)
    while len(edges) < m:
        u = rng.randrange(0, n - 1)
        v = rng.randrange(u + 1, n)
        if (u, v) not in edges:
            edges[(u, v)] = rng.randint(1, max_cap)
    return [(u, v, c) for (u, v), c in edges.items()]


def benchmark(sizes=((30, 57), (80, 167), (150, 339), (250, 566)), seed=7):
    rng = random.Random(seed)
    names = list(ALGORITHMS)
    header = f"{'V':>5}{'E':>6}" + "".join(f"{n:>18}" for n in names) + f"{'Flow':>7}"
    print("Benchmark (single run, milliseconds, seed", seed, ")")
    print(header)
    for n, m in sizes:
        base = Network(random_sparse_dag(n, m, rng))
        times, values = [], set()
        for name in names:
            t0 = time.perf_counter()
            value, _ = ALGORITHMS[name](base, 0, n - 1)
            times.append((time.perf_counter() - t0) * 1000)
            values.add(value)
        assert len(values) == 1, "algorithms disagree on benchmark graph"
        print(f"{n:>5}{m:>6}" + "".join(f"{t:>18.3f}" for t in times)
              + f"{values.pop():>7}")
    print("Timings vary by machine; use repeated trials for real conclusions.")


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Max flow in a water network")
    p.add_argument("--set", nargs=3, action="append", metavar=("FROM", "TO", "CAP"),
                   help="change (or add) a pipe capacity before solving")
    p.add_argument("--multi-sink", action="store_true",
                   help="treat North and South district as sinks (super sink)")
    p.add_argument("--scaling", action="store_true",
                   help="also run the capacity-scaling extension")
    p.add_argument("--no-bench", action="store_true", help="skip benchmark")
    p.add_argument("--svg", default="water_flow.svg", help="output SVG file")
    args = p.parse_args()

    pipes = {(u, v): c for u, v, c in SAMPLE_PIPES}
    for u, v, c in args.set or []:
        pipes[(u, v)] = int(c)
        print(f"Capacity changed: {u} -> {v} = {c} m^3/h")
    edges = [(u, v, c) for (u, v), c in pipes.items()]

    algos = dict(ALGORITHMS)
    if args.scaling:
        algos.update(EXTENSIONS)

    print("=== Single sink: Reservoir -> South district ===")
    solve_and_report(edges, SOURCE, SINK, args.svg, "Water network", algos)

    if args.multi_sink:
        print("=== Extension: both districts as sinks (super sink) ===")
        multi = with_super_terminals(
            edges, {SOURCE: None},
            {"North district": None, "South district": None})
        svg2 = args.svg.replace(".svg", "_multisink.svg")
        solve_and_report(multi, "Super source", "Super sink", svg2,
                         "Multi-sink network", algos)

    if not args.no_bench:
        benchmark()


if __name__ == "__main__":
    main()
