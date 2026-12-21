import os
import sys
import time
import heapq

import numpy as np
import matplotlib
matplotlib.use("Agg")            # render to file, no display needed
import matplotlib.pyplot as plt

try:
    import faiss
    HAVE_FAISS = True
except Exception:
    HAVE_FAISS = False
    print("[!] faiss not found -> the 3 performance figures will be skipped")

OUT = "figs"
os.makedirs(OUT, exist_ok=True)
CMAP = plt.get_cmap("tab10")

plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "axes.grid": True, "grid.alpha": .25,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    """Write a figure to ./figs and close it (keeps memory flat)."""
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


# =================================================================================
# PART 1 -- an instrumented mini-HNSW (the thing the figures are drawn from)
# =================================================================================
def copy_record(rec):
    """A snapshot of an insertion record: its own path list and links, so later steps don't change it."""
    return {**rec, "path": list(rec["path"]), "links": {L: list(v) for L, v in rec["links"].items()}}


class MiniHNSW:
    """HNSW you can inspect: keeps every layer/edge and counts distance calls."""

    def __init__(self, X, M=4, efC=64, seed=0):
        self.X = np.asarray(X, dtype=float)
        self.n = len(self.X)
        self.M, self.efC = M, efC
        self.mL = 1.0 / np.log(M)          # faiss: 1/log(M)
        self.rng = np.random.default_rng(seed)
        self.layers = [dict() for _ in range(64)]   # level -> {node: [nbrs]}
        self.entry, self.entry_level = None, -1
        self.level_counts = []             # for the level histogram figure
        self.ndist = 0                     # distance computations (cost meter)

    # ---- primitives -----------------------------------------------------------
    def dist(self, i, j):
        self.ndist += 1
        v = self.X[i] - self.X[j]
        return float(v @ v)                # squared L2 (same ordering as faiss L2)

    def level_of(self):
        """Exponential level assignment. With M=4: ~66% of nodes land on level 0."""
        u = max(self.rng.random(), 1e-12)
        return int(-np.log(u) * self.mL)

    def max_links(self, L):
        return 2 * self.M if L == 0 else self.M     # level 0 is denser (2*M)

    def link(self, a, b, L):
        """Bidirectional edge with 'keep the closest max_links' truncation."""
        lim = self.max_links(L)
        for src, dst in ((a, b), (b, a)):
            nb = self.layers[L].setdefault(src, [])
            if dst in nb:
                continue
            nb.append(dst)
            if len(nb) > lim:
                nb.sort(key=lambda o: self.dist(src, o))
                del nb[lim:]

    def snapshot(self):
        """Deep-ish copy of the whole graph, for the insertion-story figure."""
        return [{k: list(v) for k, v in lev.items()} for lev in self.layers]

    # ---- the two search primitives --------------------------------------------
    def greedy(self, q, start, L):
        """ef=1 walk on level L: hop to the closest neighbour until no improvement.
        Used on every level above the target -> O(log N) hops total."""
        cur, cur_d = start, self.dist(q, start)
        while True:
            nxt, nxt_d = cur, cur_d
            for nb in self.layers[L].get(cur, ()):
                d = self.dist(q, nb)
                if d < nxt_d:
                    nxt, nxt_d = nb, d
            if nxt == cur:
                return cur, cur_d          # local minimum on this level
            cur, cur_d = nxt, nxt_d

    def beam(self, q, start, L, ef):
        """ef-wide beam search on one level.
        cand = min-heap of frontier; res = max-heap of the ef best found.
        Stop as soon as the closest frontier node is worse than the worst result:
        that is exactly what makes efSearch a *stopping* rule."""
        d0 = self.dist(q, start)
        cand, res = [(d0, start)], [(-d0, start)]
        heapq.heapify(cand); heapq.heapify(res)
        seen = {start}
        order, step = {}, 0                # node -> expansion order (for plotting)
        while cand:
            dc, c = heapq.heappop(cand)
            if res and dc > -res[0][0]:    # nothing left can improve the result
                break
            step += 1
            order[c] = step
            for nb in self.layers[L].get(c, ()):
                if nb in seen:
                    continue
                seen.add(nb)
                d = self.dist(q, nb)
                if len(res) < ef or d < -res[0][0]:
                    heapq.heappush(cand, (d, nb))
                    heapq.heappush(res, (-d, nb))
                    while len(res) > ef:
                        heapq.heappop(res)
        return sorted((-dd, i) for dd, i in res), order, seen

    # ---- insertion -------------------------------------------------------------
    def add(self, q, snaps=None):
        L_new = self.level_of()
        self.level_counts.append(L_new)
        rec = {"node": q, "level": L_new, "path": [], "links": {},
               "phase": "graph before insertion", "layers": self.snapshot()}
        if snaps is not None:
            snaps.append(copy_record(rec))

        if self.entry is None:                       # first node becomes the entry
            self.layers[L_new].setdefault(q, [])
            self.entry, self.entry_level = q, L_new
            if snaps is not None:
                rec.update(phase="first node -> entry point",
                           layers=self.snapshot())
                snaps.append(copy_record(rec))
            return L_new

        # (1) coarse navigation: greedy, ef=1, from the top down to L_new
        ep = self.entry
        for L in range(self.entry_level, L_new, -1):
            nxt, _ = self.greedy(q, ep, L)
            if nxt != ep:
                rec["path"].append((L, ep, nxt))
            ep = nxt
        if snaps is not None:
            rec.update(phase=f"greedy descent from level {self.entry_level}",
                       layers=self.snapshot())
            snaps.append(copy_record(rec))

        # (2) refinement: efConstruction-wide beam on each level down to 0,
        #     wiring the node in as we descend.
        for L in range(min(L_new, self.entry_level), -1, -1):
            found, _, _ = self.beam(q, ep, L, self.efC)
            nbrs = [i for _, i in found[:self.max_links(L)]]
            for nb in nbrs:
                self.link(q, nb, L)
            rec["links"][L] = nbrs
            if snaps is not None:
                rec.update(phase=f"beam(ef={self.efC}) on level {L} -> new links",
                           layers=self.snapshot())
                snaps.append(copy_record(rec))
            ep = found[0][1]                          # descend from the best hit

        if L_new > self.entry_level:                  # new global entry point
            self.entry, self.entry_level = q, L_new
        if snaps is not None:
            rec.update(phase="inserted", layers=self.snapshot())
            snaps.append(copy_record(rec))
        return L_new

    # ---- query -----------------------------------------------------------------
    def search(self, q, k, ef):
        """q is a node of the graph used as the query, so it would find itself first (distance 0); it is
        left out of the result, as in brute_nn. The list is at least k + 1 long for that reason (faiss
        likewise never uses a list shorter than k)."""
        ef = max(ef, k + 1)
        self.ndist = 0
        ep, path = self.entry, []
        for L in range(self.entry_level, 0, -1):       # coarse descent
            nxt, _ = self.greedy(q, ep, L)
            if nxt != ep:
                path.append((L, ep, nxt))
            ep = nxt
        res, order, seen = self.beam(q, ep, 0, ef)     # final search on level 0
        return [i for _, i in res if i != q][:k], path, order, seen, self.ndist


# =================================================================================
# PART 2 -- the 2-D demo dataset
# =================================================================================
RNG = np.random.default_rng(7)
N2, K2, C2 = 400, 10, 6
centers = RNG.normal(size=(C2, 2)) * 6.0
labels = RNG.integers(0, C2, N2)
X2 = centers[labels] + RNG.normal(scale=0.8, size=(N2, 2))
X2 = np.clip(X2, centers.min() - 4, centers.max() + 4)


def brute_nn(X, k, exclude_self=True):
    """Exact top-k for every point (numpy). 400x400 is trivial."""
    d = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    if exclude_self:
        d[np.diag_indices_from(d)] = np.inf
    return np.argsort(d, axis=1)[:, :k], d


TRUE2, _ = brute_nn(X2, K2)
LIM = (X2[:, 0].min() - 2, X2[:, 0].max() + 2), (X2[:, 1].min() - 2, X2[:, 1].max() + 2)


def recall(true_ids, pred_ids, k):
    t, p = set(int(x) for x in np.asarray(true_ids)[:k]), set(int(x) for x in pred_ids[:k])
    return len(t & p) / len(t)


# ---- shared drawing helpers -----------------------------------------------------
def level_edges(layers, L, only=None):
    """Unique undirected edges of one level (a<b to avoid duplicates)."""
    out = []
    for a, nbs in layers[L].items():
        if only is not None and a not in only:
            continue
        for b in nbs:
            if a < b:
                out.append((a, b))
    return out


def draw_edges(ax, edges, color, lw=0.7, alpha=0.55, zorder=1, ls="-"):
    for a, b in edges:
        (x1, y1), (x2, y2) = X2[a], X2[b]
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, alpha=alpha, zorder=zorder,
                linestyle=ls, solid_capstyle="round")


def draw_all_points(ax, size=22, color="0.82", zorder=2):
    ax.scatter(X2[:, 0], X2[:, 1], s=size, c=color, zorder=zorder, linewidths=0)


def style_ax(ax, title, around=None, radius=2.5):
    """Equal axes over the whole dataset, or a window of `radius` around point `around`.
    An empty title keeps the one already set."""
    if around is None:
        ax.set_xlim(*LIM[0]); ax.set_ylim(*LIM[1])
    else:
        x, y = X2[around]
        ax.set_xlim(x - radius, x + radius); ax.set_ylim(y - radius, y + radius)
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, fontsize=10)


# =================================================================================
# PART 3 -- structural figures
# =================================================================================
def build_toy():
    """Build the demo graph once; reuse it for every structural figure."""
    idx = MiniHNSW(X2, M=4, efC=64, seed=3)
    for i in range(N2):
        idx.add(i)
    return idx


def fig1_data():
    """What HNSW is searching over: clustered data. Uniform noise would be much
    harder -- all pairwise distances become similar and 'nearest' stops meaning
    much. Real embeddings look like this (clusters/manifolds), which is why
    graph-based ANN works at all."""
    fig, ax = plt.subplots(figsize=(7.2, 6))
    for c in range(C2):
        m = labels == c
        ax.scatter(X2[m, 0], X2[m, 1], s=32, color=CMAP(c), alpha=.85, label=f"cluster {c}")
    qid = 233                                    # a fixed, readable example
    nb = TRUE2[qid]
    ax.scatter(X2[nb, 0], X2[nb, 1], s=170, facecolors="none", edgecolors="crimson",
               lw=2.0, zorder=5, label=f"true top-{K2}")
    ax.scatter(*X2[qid], marker="X", s=280, c="crimson", ec="black", zorder=6, label="query")
    style_ax(ax, "Fig 1 — the dataset: points cluster, so 'neighbour' is local\n"
                 "HNSW exploits this: a greedy walk quickly reaches the right region")
    ax.legend(loc="upper left", fontsize=8, framealpha=.9)
    save(fig, "fig1_data.png")


def fig2_levels(idx):
    """Left: measured level histogram vs theory. Right: how few nodes survive
    on the upper levels. This is why the top of the hierarchy is a cheap
    'highway' and why build/search cost is O(log N) hops, not O(N)."""
    counts = np.bincount(idx.level_counts)
    ls = np.arange(len(counts))
    M = float(idx.M)                       # a float: numpy refuses integer ** negative integer
    expected = N2 * (M ** (-ls) - M ** (-np.minimum(ls + 1, 50)))

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].bar(ls, counts, color=CMAP(2), alpha=.85, label="measured")
    axs[0].plot(ls, expected, "o--", color="crimson", label=f"theory  N·(M⁻ˡ − M⁻ˡ⁻¹)")
    axs[0].set_xlabel("level l"); axs[0].set_ylabel("number of nodes")
    axs[0].set_title(f"Level histogram (M={M}, N={N2})\n"
                     f"≈{counts[0]/N2:.0%} of nodes sit on level 0 only")
    axs[0].legend()

    surv = np.array([(np.array(idx.level_counts) >= l).sum() for l in range(0, 12)])
    axs[1].plot(range(12), surv, "o-", color=CMAP(0), label="measured")
    axs[1].plot(range(12), N2 * M ** (-np.arange(12)), "--", color="crimson",
                label=f"theory  N·M⁻ˡ")
    axs[1].set_yscale("log"); axs[1].set_xlabel("level l")
    axs[1].set_ylabel("nodes with level ≥ l  (log)")
    axs[1].set_title("Geometric decay: each level up is ~M× sparser\n"
                     "⇒ O(log_M N) levels, ~log N greedy hops per query")
    axs[1].legend()
    fig.suptitle("Fig 2 — the 'skyscraper': P(level ≥ l) = M⁻ˡ", y=1.03)
    save(fig, "fig2_levels_stats.png")


def fig3_overlay(idx):
    """All layers drawn on one canvas, edges coloured by the level they live on.
    The visual punch-line: upper levels have LONG edges (long-range jumps),
    level 0 has SHORT edges (local refinement)."""
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    cols = {L: CMAP(L) for L in range(1, 10)}; cols[0] = "0.75"   # links in their level's point colour; level 0 grey
    draw_all_points(ax, size=18)
    for L in range(idx.entry_level + 1):
        draw_edges(ax, level_edges(idx.layers, L), cols.get(L, "k"),
                   lw={0: .5, 1: 1.1, 2: 1.6, 3: 2.0, 4: 2.4}.get(L, 2.4),
                   alpha={0: .5, 1: .8, 2: .85, 3: .9, 4: .95}.get(L, .9))
        nodes = sorted(idx.layers[L])
        ax.scatter(X2[nodes, 0], X2[nodes, 1], s=25 + 18 * L,
                   c=[CMAP(L)], zorder=4, linewidths=.5,
                   label=f"level {L}: {len(nodes)} nodes")
    ax.scatter(*X2[idx.entry], marker="*", s=520, c="crimson", ec="black",
               zorder=6, label=f"entry point (level {idx.entry_level})")
    style_ax(ax, "Fig 3 — the hierarchy on one canvas\n"
                 "grey = level 0 (all nodes, short edges) · coloured = upper levels (long edges)")
    ax.legend(loc="upper left", fontsize=8, framealpha=.9)
    save(fig, "fig3_hierarchy_overlay.png")


def fig4_per_level(idx):
    """Side-by-side panels: level l contains ONLY the nodes whose sampled level
    is >= l. Note how level 0 carries every node and 2*M edges each, while the
    top level is a handful of nodes with M edges each."""
    nl = idx.entry_level + 1
    fig, axs = plt.subplots(1, nl, figsize=(4.1 * nl, 4.2))
    axs = np.atleast_1d(axs)
    cols = {L: CMAP(L) for L in range(1, 10)}; cols[0] = "0.45"
    for L, ax in enumerate(axs):
        draw_all_points(ax, size=12)
        nodes = sorted(idx.layers[L])
        draw_edges(ax, level_edges(idx.layers, L), cols.get(L, "k"), lw=1.1, alpha=.9)
        ax.scatter(X2[nodes, 0], X2[nodes, 1], s=40, c=[CMAP(L)], zorder=4,
                   linewidths=.4)
        deg = [len(idx.layers[L].get(n, [])) for n in nodes]
        ax.set_title(f"level {L}\n{len(nodes)} nodes · max links "
                     f"{idx.max_links(L)} · mean deg {np.mean(deg) if deg else 0:.1f}",
                     fontsize=9)
        style_ax(ax, "")
    fig.suptitle("Fig 4 — level l holds exactly the nodes with level ≥ l "
                 "(level 0 stores 2·M links, upper levels M)", y=1.02)
    save(fig, "fig4_per_level.png")


def fig5_insertion():
    """Step-by-step INSERT of one node. This is the heart of the build phase:
    random level -> greedy descent (ef=1) -> efConstruction beam per level ->
    wire up to max_links neighbours, then descend from the best hit.
    Built on its own graph of every point except 233, so 233 is new when it is added."""
    q = 233
    idx_base = MiniHNSW(X2, M=4, efC=64, seed=3)
    for i in range(N2):
        if i != q:
            idx_base.add(i)
    snaps = []
    idx_base.add(q, snaps=snaps)                    # insert one specific node
    if len(snaps) > 4:                              # keep the story short
        snaps = [snaps[0], snaps[1], snaps[-2], snaps[-1]]
    fig, axs = plt.subplots(1, len(snaps), figsize=(4.2 * len(snaps), 4.4))
    axs = np.atleast_1d(axs)
    for ax, s in zip(axs, snaps):
        layers = s["layers"]
        draw_all_points(ax, size=14)
        for L in range(idx_base.entry_level + 1):
            draw_edges(ax, level_edges(layers, L), "0.7", lw=.5, alpha=.5)
        # the node being inserted, always visible
        ax.scatter(*X2[q], marker="X", s=230, c="crimson", ec="black", zorder=7)
        # greedy hops (drawn geometrically even though they happened up top)
        for (La, a, b) in s["path"]:
            (x1, y1), (x2, y2) = X2[a], X2[b]
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=6,
                        arrowprops=dict(arrowstyle="-|>", color="crimson", lw=1.8,
                                        ls="--", alpha=.9))
        # links created at this step
        for L, nbrs in s["links"].items():
            for nb in nbrs:
                (x1, y1), (x2, y2) = X2[q], X2[nb]
                ax.plot([x1, x2], [y1, y2], color="#2ca02c", lw=1.8, zorder=6)
        ax.set_title(f"{s['phase']}\nnode {q} sampled level = {s['level']}", fontsize=9)
        style_ax(ax, "", around=q if s["links"] else None, radius=2.0)   # zoomed once links exist
    fig.suptitle("Fig 5 — insertion: red X = new node · red dashed = greedy hops · "
                 "green = links it creates\n"
                 "faiss: this all happens inside one index.add(xb) call, multi-threaded",
                 y=1.06)
    save(fig, "fig5_insertion_steps.png")


def pick_trap_query(idx, k=K2, ef_bad=1, ef_good=64, pool=120):
    """Find a query where greedy (ef=1) gets stuck but a wide beam succeeds --
    i.e. a concrete instance of the local-minimum problem."""
    best = None
    rng = np.random.default_rng(0)
    for q in rng.integers(0, N2, pool):
        r1 = recall(TRUE2[q], idx.search(int(q), k, ef_bad)[0], k)
        rg = recall(TRUE2[q], idx.search(int(q), k, ef_good)[0], k)
        if best is None or (rg - r1) > best[0]:
            best = (rg - r1, int(q), r1, rg)
    return best[1], best[2], best[3]


def plot_level0_search(ax, idx, q, ef, k=K2, title=""):
    """Draw the level-0 beam search for one query: grey = graph, blue = explored,
    numbered = expansion order, red ring = returned neighbours."""
    pred, path, order, seen, ndist = idx.search(q, k, ef)
    draw_all_points(ax, size=14)
    draw_edges(ax, level_edges(idx.layers, 0), "0.72", lw=.55, alpha=.55)
    rest = seen - set(order)
    if rest:
        r = np.array(list(rest))
        ax.scatter(X2[r, 0], X2[r, 1], s=55, c="#9ecae1", zorder=4,
                   edgecolors="#3182bd", linewidths=.8)
    if order:
        o = np.array(list(order))
        ax.scatter(X2[o, 0], X2[o, 1], s=95, c="#3182bd", zorder=5,
                   edgecolors="navy", linewidths=.8)
        for node, step in order.items():
            ax.annotate(str(step), X2[node], fontsize=6.5, ha="center", va="center",
                        color="white", zorder=6, fontweight="bold")
    p = np.array(pred)
    ax.scatter(X2[p, 0], X2[p, 1], s=210, facecolors="none", edgecolors="crimson",
               lw=2.0, zorder=6)
    ax.scatter(*X2[q], marker="X", s=250, c="crimson", ec="black", zorder=7)
    rec = recall(TRUE2[q], pred, k)
    ax.set_title(f"{title}\nefSearch={ef} (list used: {max(ef, k + 1)})\n"
                 f"recall@{k} {rec:.2f} · {ndist} distance evals", fontsize=9)
    style_ax(ax, "", around=q)                       # zoomed on the query: the search is local
    return rec, ndist


def fig6_greedy_trap(idx):
    """Why efSearch must be > 1: greedy is a hill-climb on a graph, and graphs are
    full of local minima. ef=1 stops at the first node with no closer neighbour;
    a wider beam keeps several frontier candidates alive and escapes."""
    q, r1, r64 = pick_trap_query(idx)
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.2))
    plot_level0_search(axs[0], idx, q, 1, title="short list")
    plot_level0_search(axs[1], idx, q, 64, title="long list")
    axs[0].annotate("narrow list:\nthe walk stops before\nreaching some true\nneighbours",
                    xy=X2[q], xytext=(X2[q][0] + 1.6, X2[q][1] + 1.6),
                    fontsize=8, color="crimson",
                    arrowprops=dict(arrowstyle="->", color="crimson"))
    fig.suptitle(f"Fig 6 — the greedy trap (query {q}: ef=1 recall={r1:.2f}, "
                 f"ef=64 recall={r64:.2f})\n"
                 "numbers = order in which nodes were EXPANDED · blue = frontier · "
                 "red rings = returned neighbours", y=1.04)
    save(fig, "fig6_greedy_trap.png")


def fig7_efsearch_paths(idx):
    """The recall/latency dial, made visible: as efSearch grows the explored
    neighbourhood grows, recall saturates, and the cost grows roughly linearly."""
    q = 233
    ess = [1, 4, 16, 64]
    fig, axs = plt.subplots(1, len(ess), figsize=(4.3 * len(ess), 4.6))
    for ax, ef in zip(axs, ess):
        plot_level0_search(ax, idx, q, ef, title=f"level-0 beam search")
    fig.suptitle(f"Fig 7 — efSearch is a SEARCH-TIME knob (query {q}, graph fixed)\n"
                 "faiss:  index.hnsw.efSearch = 64   then   index.search(xq, k)",
                 y=1.05)
    save(fig, "fig7_efsearch_paths.png")


# =================================================================================
# PART 4 -- FAISS figures (real recall / latency numbers)
# =================================================================================
def faiss_dataset(N=5000, d=32, C=20, nq=500, seed=1):
    """32-d clustered data: realistic-ish, and small enough to be fast."""
    r = np.random.default_rng(seed)
    ctr = r.normal(size=(C, d)) * 10.0
    xb = (ctr[r.integers(0, C, N)] + r.normal(scale=1.0, size=(N, d))).astype(np.float32)
    xq = (ctr[r.integers(0, C, nq)] + r.normal(scale=1.0, size=(nq, d))).astype(np.float32)
    return xb, xq


def faiss_sweep(M, efC, xb, xq, I_true, k=10, ef_list=(1, 2, 4, 8, 16, 32, 64, 128, 256)):
    """Build one IndexHNSWFlat and sweep efSearch. Returns recall + latency."""
    idx = faiss.IndexHNSWFlat(xb.shape[1], M, faiss.METRIC_L2)
    idx.hnsw.efConstruction = efC            # MUST be set before add()
    t0 = time.perf_counter()
    idx.add(xb)
    build_s = time.perf_counter() - t0
    idx.search(xq, k)                        # warm-up
    out = {"M": M, "efC": efC, "build_s": build_s, "ef": [], "recall": [], "ms": []}
    for ef in ef_list:
        idx.hnsw.efSearch = ef               # <- the only line that changes
        t = time.perf_counter()
        for _ in range(3):
            _, I = idx.search(xq, k)
        ms = (time.perf_counter() - t) / 3 * 1e3
        rec = np.mean([len(set(I_true[i][:k]) & set(I[i][:k])) / k for i in range(len(xq))])
        out["ef"].append(ef); out["recall"].append(rec); out["ms"].append(ms)
        print(f"    M={M:<3} efC={efC:<4} ef={ef:<4} recall={rec:.4f}  {ms:6.2f} ms")
    return out


def fig8_recall_latency(xb, xq, I_true):
    """efConstruction affects build cost AND the quality of the graph you get,
    so it shifts the whole recall curve; efSearch just slides along it."""
    efC_sweeps = [faiss_sweep(16, efC, xb, xq, I_true) for efC in (40, 100, 400)]
    M_sweeps = [faiss_sweep(M, 200, xb, xq, I_true) for M in (4, 8, 16, 32)]

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    for s, c in zip(efC_sweeps, ("#a6cee3", "#1f78b4", "#b2df8a")):
        axs[0].plot(s["ef"], s["recall"], "o-", c=c,
                    label=f"M=16, efConstruction={s['efC']} (build {s['build_s']:.1f}s)")
    axs[0].set_xscale("log"); axs[0].set_xlabel("efSearch (log)")
    axs[0].set_ylabel(f"recall@10"); axs[0].set_ylim(0, 1.02)
    axs[0].set_title("efConstruction shifts the curve\n(paid once, at build time)")
    axs[0].legend(fontsize=8)

    for s in efC_sweeps:
        axs[1].plot(s["ef"], s["ms"], "o-", label=f"efC={s['efC']}")
    axs[1].set_xscale("log"); axs[1].set_xlabel("efSearch (log)")
    axs[1].set_ylabel("ms per search call"); axs[1].set_title("latency ≈ linear in efSearch")
    axs[1].legend(fontsize=8)

    for s, c in zip(M_sweeps, ("#999999", "#ff7f0e", "#2ca02c", "#d62728")):
        axs[2].plot(s["ef"], s["recall"], "o-", c=c,
                    label=f"M={s['M']} (build {s['build_s']:.1f}s)")
    axs[2].set_xscale("log"); axs[2].set_xlabel("efSearch (log)")
    axs[2].set_ylabel("recall@10"); axs[2].set_ylim(0, 1.02)
    axs[2].set_title("M = connectivity: more links ⇒ better recall,\nmore RAM, slower build")
    axs[2].legend(fontsize=8)
    fig.suptitle("Fig 8 — FAISS tuning: recall@10 vs efSearch "
                 f"(N={len(xb)}, d={xb.shape[1]}, k=10, {len(xq)} queries)\n"
                 "faiss defaults: M=32, efConstruction=40, efSearch=16", y=1.06)
    save(fig, "fig8_faiss_tuning.png")
    return M_sweeps


def fig9_memory(M_sweeps):
    """HNSW is memory-hungry: the vectors (Flat codes) dominate, but the graph
    adds 2*M*4 bytes/node. Shows why people pair HNSW with SQ8/PQ."""
    N, d = 1_000_000, 128
    Ms = [8, 16, 32, 48]
    vec_flat = N * d * 4 / 1e6
    vec_sq8 = N * d * 1 / 1e6
    graph = [N * 2 * M * 4 / 1e6 for M in Ms]              # level-0 links (int32)
    upper = [N * 4 * M / (M - 1) / 1e6 for M in Ms]        # ~M links per upper level
    x = np.arange(len(Ms)); w = 0.38

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    for off, (name, vec, col) in enumerate([("IndexHNSWFlat (f32)", vec_flat, "#1f78b4"),
                                            ("IndexHNSWSQ (8-bit)", vec_sq8, "#33a02c")]):
        b1 = axs[0].bar(x + off * w - w / 2, [vec] * len(Ms), w, color=col, label=name)
        b2 = axs[0].bar(x + off * w - w / 2, graph, w, bottom=[vec] * len(Ms),
                        color="#ff7f0e", label="HNSW graph (2·M links · 4B)")
        axs[0].bar(x + off * w - w / 2, upper, w,
                   bottom=[vec + g for vec, g in zip([vec] * len(Ms), graph)],
                   color="#6a3d9a", label="upper-level links")
    axs[0].axhline(1024, ls="--", c="crimson", label="1 GB reference budget")
    axs[0].set_yscale("log"); axs[0].set_xticks(x)
    axs[0].set_xticklabels([f"M={m}" for m in Ms])
    axs[0].set_ylabel("RAM for 1M vectors, d=128 (MB, log)")
    axs[0].set_title(f"Memory footprint (N={N:,}, d={d})\n"
                     f"vectors {vec_flat:.0f} MB + graph {graph[1]:.0f} MB at M=16")
    axs[0].legend(fontsize=7, ncol=2)

    for s, c in zip(M_sweeps, ("#999999", "#ff7f0e", "#2ca02c", "#d62728")):
        axs[1].plot(s["ef"], s["recall"], "o-", c=c, label=f"M={s['M']}")
    axs[1].set_xscale("log"); axs[1].set_xlabel("efSearch (log)")
    axs[1].set_ylabel("recall@10"); axs[1].set_ylim(0, 1.02)
    axs[1].set_title("recall per unit of graph memory\n(same data as Fig 8)")
    axs[1].legend(fontsize=8)
    fig.suptitle("Fig 9 — what HNSW costs you: RAM (graph) and connectivity (M)", y=1.04)
    save(fig, "fig9_M_and_memory.png")


def fig10_scaling():
    """Analytic budget: brute force touches every vector; HNSW touches
    ~ef·M·log(N). This is the entire reason the index exists."""
    Ns = np.logspace(3, 8, 60)
    ef, M = 64, 16
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(Ns, Ns, color="0.4", lw=2, label="IndexFlatL2  (N distance evals)")
    ax.loglog(Ns, ef * M * np.log2(Ns), color="#1f78b4", lw=2.2,
              label=f"HNSW  (≈ ef·M·log₂N, ef={ef}, M={M})")
    for N, lbl in [(1e3, "1e3"), (1e5, "1e5"), (1e7, "1e7"), (1e8, "1e8")]:
        ax.annotate(f"N={lbl}\n{N/(ef*M*np.log2(N)):.0f}x fewer",
                    (N, ef * M * np.log2(N)), fontsize=8, xytext=(6, -22),
                    textcoords="offset points", color="#1f78b4")
    ax.set_xlabel("database size N"); ax.set_ylabel("distance computations / query")
    ax.set_title("Fig 10 — where the speedup comes from\n"
                 "brute force = O(N) · HNSW = O(log N) hops + O(ef·M) refinements")
    ax.legend()
    save(fig, "fig10_scaling_budget.png")


# =================================================================================
# PART 5 -- main
# =================================================================================
def main():
    print("\n=== building the toy 2-D graph (M=4, efConstruction=64) ===")
    t0 = time.perf_counter()
    toy = build_toy()
    print(f"    {toy.n} points, {toy.entry_level+1} levels, "
          f"entry={toy.entry}, built in {time.perf_counter()-t0:.2f}s")

    # sanity check: the toy behaves like faiss (recall rises with efSearch)
    print("\n=== toy self-check: recall@10 vs efSearch (vs exact brute force) ===")
    for ef in (1, 4, 16, 64, 256):
        rs, costs = [], []
        for q in range(0, N2, 4):
            pred, _, _, _, nd = toy.search(q, K2, ef)
            rs.append(recall(TRUE2[q], pred, K2)); costs.append(nd)
        print(f"    efSearch={ef:<4} recall@10={np.mean(rs):.3f}   "
              f"mean distance evals={np.mean(costs):.0f}  (brute force = {N2})")

    print("\n=== structural figures ===")
    fig1_data()
    fig2_levels(toy)
    fig3_overlay(toy)
    fig4_per_level(toy)
    fig5_insertion()
    fig6_greedy_trap(toy)
    fig7_efsearch_paths(toy)

    if HAVE_FAISS:
        print("\n=== FAISS figures (32-d clustered data, exact top-10 from IndexFlatL2) ===")
        xb, xq = faiss_dataset()
        flat = faiss.IndexFlatL2(xb.shape[1])
        flat.add(xb)
        _, I_true = flat.search(xq, 10)
        M_sweeps = fig8_recall_latency(xb, xq, I_true)
        fig9_memory(M_sweeps)
    fig10_scaling()
    print(f"\nall figures in ./{OUT}")


if __name__ == "__main__":
    main()