"""
analyser_benchmark.py
Place simplement episodes.csv et steps.csv dans le même dossier que ce script,
puis lance :
    python analyser_benchmark.py

Options facultatives :
    python analyser_benchmark.py --run SAC_SOTA_LateFusion_v1 --tag latefusion --title "Network (i): LateFusion"
    python analyser_benchmark.py --skip-steps   (si tu veux aller plus vite sans lire steps.csv)
"""

import argparse
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HUMAN_RECORD_S = 52.6
TIME_STEP_S = 0.05

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def slugify(text):
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", str(text)).strip("_").lower()


def load_events(events_path):
    """Charge un CSV d'evenements avec colonnes: session,label (session = YYYYMMDD_HHMMSS)."""
    if not events_path or not os.path.exists(events_path):
        return None
    ev = pd.read_csv(events_path)
    if not {"session", "label"}.issubset(ev.columns):
        raise ValueError("events.csv doit avoir les colonnes: session,label")
    return list(ev[["session", "label"]].itertuples(index=False, name=None))


def session_first_episode(train_ep, session):
    """Index (base 1) du premier episode d'entraînement de la session donnee."""
    rows = train_ep[train_ep["session"] == str(session)]
    if len(rows) == 0:
        return None
    return int(rows.index[0]) + 1


def add_event_markers(ax, train_ep, events, fontsize=6.5, max_rows=3):
    """Lignes verticales + etiquettes horizontales lisibles aux changements importants.

    A appeler APRES tight_layout(). Chaque etiquette est posee a l'HORIZONTALE,
    juste a cote de sa ligne pointillee (jamais dessus), avec un fond blanc
    semi-transparent qui la rend lisible meme au-dessus des courbes. La largeur
    reelle (en pixels) de chaque texte est mesuree via le renderer, puis les
    etiquettes sont reparties automatiquement sur plusieurs rangees (de haut en
    bas) sans jamais se chevaucher.
    """
    if not events:
        return 0
    items = []
    for session, label in events:
        ep = session_first_episode(train_ep, session)
        if ep is None:
            print(f"[Warn] session {session} absente des episodes train, evenement ignore: {label}")
            continue
        items.append((int(ep), str(label)))
    if not items:
        return 0
    items.sort()

    fig = ax.figure
    fig.canvas.draw()  # necessaire pour mesurer le texte rendu
    renderer = fig.canvas.get_renderer()
    ax_bb = ax.get_window_extent(renderer)
    ax_w_px = max(ax_bb.width, 1.0)
    ax_h_px = max(ax_bb.height, 1.0)

    xmin, xmax = ax.get_xlim()
    span = max(xmax - xmin, 1e-9)

    from matplotlib.font_manager import FontProperties
    prop = FontProperties(size=fontsize)

    pad_px = fontsize * 0.28 * fig.dpi / 72.0  # bord du fond blanc autour du texte
    gap_px = pad_px + 3.0                      # espace entre la ligne pointillee et le texte
    inter_px = 6.0                             # espace minimum entre deux etiquettes d'une rangee

    # 1) mesure pixel reelle de chaque label + position horizontale cible
    boxes = []  # [ep, label, left_px, right_px, ha]
    for ep, label in items:
        w, h, _ = renderer.get_text_width_height_descent(label, prop, False)
        w += 2 * pad_px
        xf_px = (ep - xmin) / span * ax_w_px
        ha = "left"
        left = xf_px + gap_px
        if left + w > ax_w_px - 2.0:  # trop pres du bord droit : on bascule a gauche de la ligne
            ha = "right"
            left = xf_px - gap_px - w
        boxes.append([ep, label, left, left + w, ha])

    # 2) repartition en rangees sans aucun chevauchement (intervalles en px)
    text_h = renderer.get_text_width_height_descent("Ag", prop, False)[1]
    row_step = text_h + 2 * pad_px + 4.0
    row_boxes = [[] for _ in range(max_rows)]
    placed = 0
    placed_texts = []
    for ep, label, left, right, ha in boxes:
        row = None
        for r in range(max_rows):
            if all(right <= b0 - inter_px or left >= b1 + inter_px for b0, b1 in row_boxes[r]):
                row = r
                break
        if row is None:
            # tres dense : on choisit la rangee avec le plus d'espace libre a cet endroit
            def free_space(r):
                if not row_boxes[r]:
                    return ax_w_px
                gaps = []
                prev = 0.0
                for b0, b1 in sorted(row_boxes[r]):
                    gaps.append(b0 - prev)
                    prev = b1
                gaps.append(ax_w_px - prev)
                return max(gaps)
            row = max(range(max_rows), key=free_space)
        row_boxes[row].append((left, right))

        # 3) trace : ligne + etiquette (coordonnees converties en fractions d'axes).
        #    Attention : avec ha="right", le texte est ancre par son bord DROIT.
        ax.axvline(ep, color="#7A7A7A", linestyle=":", linewidth=0.9, zorder=1)
        y_frac = 1.0 - (3.0 + row * row_step) / ax_h_px
        anchor_x = (right if ha == "right" else left) / ax_w_px
        t = ax.text(anchor_x, y_frac, label, transform=ax.transAxes, fontsize=fontsize,
                    color="#303030", ha=ha, va="top", zorder=6, clip_on=False,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                              edgecolor="#9A9A9A", linewidth=0.4, alpha=0.92))
        placed_texts.append(t)
        placed += 1

    # 4) auto-controle : verifie sur le rendu final qu'aucune etiquette n'en chevauche une autre
    fig.canvas.draw()
    for i in range(len(placed_texts)):
        for j in range(i + 1, len(placed_texts)):
            b1 = placed_texts[i].get_window_extent(renderer)
            b2 = placed_texts[j].get_window_extent(renderer)
            m = pad_px
            if (b1.x0 - m < b2.x1 + m and b2.x0 - m < b1.x1 + m and
                    b1.y0 - m < b2.y1 + m and b2.y0 - m < b1.y1 + m):
                print(f"[Warn] etiquettes d'evenements qui se chevauchent: "
                      f"'{placed_texts[i].get_text()}' / '{placed_texts[j].get_text()}'")
    return placed


def load_episodes(ep_path, run_name=None, speed_scale=3.6):
    if not os.path.exists(ep_path):
        raise FileNotFoundError(f"Fichier introuvable : {ep_path}")
    df = pd.read_csv(ep_path)
    if run_name:
        df = df[df["run"] == run_name].copy()
    if len(df) == 0:
        raise ValueError(f"Aucune ligne trouvée pour run='{run_name}' dans {ep_path}")

    df = df.reset_index(drop=True)
    if "phase" not in df.columns:
        df["phase"] = "train"
    df["lap_time_s"] = pd.to_numeric(df["lap_time_s"], errors="coerce")
    df["mean_speed_kmh"] = df["mean_speed"] * speed_scale
    df["max_speed_kmh"] = df["max_speed"] * speed_scale
    df["cum_steps"] = df["steps"].cumsum()
    return df


def load_steps_optimized(st_path, run_name=None, speed_scale=3.6, needed=None):
    if not st_path or not os.path.exists(st_path):
        return None
    usecols = ["run", "phase", "session", "episode", "step", "speed", "progress", "gas", "brake", "steer"]
    dtypes = {
        "run": str, "phase": str, "session": str,
        "episode": np.int32, "step": np.int32,
        "speed": np.float32, "progress": np.float32,
        "gas": np.float32, "brake": np.float32, "steer": np.float32,
    }
    # Lecture par chunks + filtrage leger pour tenir en memoire sur les gros fichiers.
    # needed = ensemble de cles (phase, session, episode) a conserver ; si None,
    # tout le run est conserve (comportement d'origine).
    chunks = []
    for chunk in pd.read_csv(st_path, usecols=usecols, dtype=dtypes, chunksize=1_000_000):
        if run_name:
            chunk = chunk[chunk["run"] == run_name]
        if needed is not None and len(chunks) >= 0:
            key = list(zip(chunk["phase"], chunk["session"], chunk["episode"]))
            chunk = chunk[[k in needed for k in key]]
        if len(chunk):
            chunks.append(chunk)
    if not chunks:
        return None
    df = pd.concat(chunks, ignore_index=True)
    for c in ("run", "phase", "session"):
        df[c] = df[c].astype("category")
    df["speed_kmh"] = df["speed"] * speed_scale
    return df


def compute_and_save_summary(episodes, tag, title, out_dir):
    train_ep = episodes[episodes["phase"] == "train"].copy().reset_index(drop=True)
    eval_ep = episodes[episodes["phase"] == "eval"].copy().reset_index(drop=True)

    train_fin = train_ep[train_ep["finished"] == 1]
    train_inc = train_ep[train_ep["finished"] == 0]
    eval_fin = eval_ep[eval_ep["finished"] == 1]

    total_steps = int(train_ep["steps"].sum())
    sim_hours = total_steps * TIME_STEP_S / 3600.0

    comp_roll_100 = train_ep["finished"].rolling(window=100, min_periods=100).mean() * 100.0
    if comp_roll_100.notna().any():
        peak_idx = int(comp_roll_100.idxmax())
        peak_comp_100 = float(comp_roll_100.loc[peak_idx])
        peak_window_str = f"episodes {peak_idx - 98} to {peak_idx + 1}"
    else:
        peak_comp_100 = float(train_ep["finished"].mean() * 100.0)
        peak_window_str = f"episodes 1 to {len(train_ep)}"

    last_100_comp = float(train_ep["finished"].tail(100).mean() * 100.0)

    lines = []
    lines.append("=" * 72)
    lines.append(f"BENCHMARK REPORT: {title} (tag='{tag}')")
    lines.append("=" * 72)
    lines.append(f"Training episodes          : {len(train_ep)}")
    lines.append(f"Environment steps          : {total_steps:,} ({sim_hours:.2f} h at 20 Hz)")
    lines.append(f"Completed laps (train)     : {len(train_fin)} ({100.0 * len(train_fin) / max(1, len(train_ep)):.1f}%)")
    lines.append(f"Mean final progress        : {train_ep['final_progress'].mean() * 100.0:.1f}%")
    lines.append(f"Peak 100-ep completion     : {peak_comp_100:.1f}% ({peak_window_str})")
    lines.append(f"Last 100-ep completion     : {last_100_comp:.1f}%")

    if len(train_fin) > 0:
        first_idx = int(train_fin.index[0])
        first_steps = int(train_ep.loc[first_idx, "cum_steps"])
        best_row = train_fin.loc[train_fin["lap_time_s"].idxmin()]
        top10 = train_fin.nsmallest(10, "lap_time_s")
        lines.append(f"First completed lap        : episode {first_idx + 1} (at {first_steps:,} steps)")
        lines.append(f"Best training lap          : {best_row['lap_time_s']:.3f} s (episode {int(best_row.name) + 1})")
        lines.append(f"Median training lap        : {train_fin['lap_time_s'].median():.3f} s")
        lines.append(f"Mean training lap          : {train_fin['lap_time_s'].mean():.3f} +/- {train_fin['lap_time_s'].std():.3f} s")
        lines.append(f"Last 50 laps mean / median : {train_fin['lap_time_s'].tail(50).mean():.3f} s / {train_fin['lap_time_s'].tail(50).median():.3f} s")
        lines.append(f"Top-10 laps avg speed      : {top10['mean_speed_kmh'].mean():.1f} km/h (peak: {top10['max_speed_kmh'].max():.1f} km/h)")
        lines.append(f"Mean return (finished)     : {train_fin['total_reward'].mean():.1f}")
    if len(train_inc) > 0:
        lines.append(f"Mean return (incomplete)   : {train_inc['total_reward'].mean():.1f}")

    if len(eval_ep) > 0:
        lines.append("-" * 72)
        lines.append(f"Deterministic eval (--test): {len(eval_ep)} episodes | {len(eval_fin)} completed ({100.0 * len(eval_fin) / len(eval_ep):.1f}%)")
        if len(eval_fin) > 0:
            best_eval = eval_fin.loc[eval_fin["lap_time_s"].idxmin()]
            lines.append(f"Best eval lap              : {best_eval['lap_time_s']:.3f} s (max speed: {best_eval['max_speed_kmh']:.1f} km/h, mean: {best_eval['mean_speed_kmh']:.1f} km/h)")
            lines.append(f"Median eval lap            : {eval_fin['lap_time_s'].median():.3f} s")
            lines.append(f"Mean eval lap              : {eval_fin['lap_time_s'].mean():.3f} +/- {eval_fin['lap_time_s'].std():.3f} s")

    if len(train_inc) > 0:
        lines.append("-" * 72)
        lines.append(f"FAILURE LOCALIZATION ({len(train_inc)} incomplete training episodes):")
        under_10 = (train_inc["final_progress"] < 0.10).mean() * 100.0
        lines.append(f"  Early failures (< 10% progress): {under_10:.1f}% ({int((train_inc['final_progress'] < 0.10).sum())} episodes)")
        bins = np.linspace(0.0, 1.0, 51)
        counts, edges = np.histogram(train_inc["final_progress"].clip(0, 0.9999), bins=bins)
        top_bins = np.argsort(counts)[::-1][:4]
        for b_idx in top_bins:
            pct_fail = 100.0 * counts[b_idx] / len(train_inc)
            lines.append(f"  Hotspot {edges[b_idx]*100:4.0f}% - {edges[b_idx+1]*100:4.0f}% : {counts[b_idx]:4d} episodes ({pct_fail:.1f}% of failures)")

    lines.append("-" * 72)
    lines.append("LATEX BLOCK TABLE ROWS (200-episode blocks):")
    block_size = 200
    for start in range(0, len(train_ep), block_size):
        sub = train_ep.iloc[start:start + block_size]
        sub_fin = sub[sub["finished"] == 1]
        best_str = f"{sub_fin['lap_time_s'].min():.2f}" if len(sub_fin) > 0 else "--"
        lines.append(
            f"{start + 1}--{start + len(sub)} & {sub['total_reward'].mean():.1f} & "
            f"{sub['final_progress'].mean() * 100.0:.1f} & {sub['finished'].mean() * 100.0:.1f} & "
            f"{sub['mean_speed_kmh'].mean():.1f} & {best_str} \\\\"
        )

    report_text = "\n".join(lines)
    print(report_text)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"summary_{tag}.txt"), "w", encoding="utf-8") as f:
        f.write(report_text + "\n")


def plot_learning_curves(episodes, tag, title, out_dir, events=None):
    """Affiche uniquement la progression finale (%) et le retour cumulé moyen (50 épisodes)."""
    train_ep = episodes[episodes["phase"] == "train"].copy().reset_index(drop=True)
    ep_x = np.arange(1, len(train_ep) + 1)

    prog_roll = train_ep["final_progress"].rolling(window=50, min_periods=1).mean() * 100.0
    ret_roll = train_ep["total_reward"].rolling(window=50, min_periods=1).mean()

    fig, ax_prog = plt.subplots(figsize=(8.6, 4.2))

    # Axe gauche : progression finale (%)
    color_prog = "#2E8B57"
    ax_prog.plot(ep_x, train_ep["final_progress"] * 100.0, color=color_prog, alpha=0.08, linewidth=0.6)
    l1, = ax_prog.plot(ep_x, prog_roll, color=color_prog, linewidth=2.0, label="Final progress (50-ep avg)")
    ax_prog.set_ylabel("Final Progress (%)", color=color_prog)
    ax_prog.tick_params(axis="y", labelcolor=color_prog)
    ax_prog.set_xlabel("Training Episode")
    ax_prog.set_ylim(-5, 108)

    # Axe droit : retour cumulé
    ax_ret = ax_prog.twinx()
    ax_ret.grid(False)
    color_ret = "#004A99"
    ax_ret.plot(ep_x, train_ep["total_reward"], color=color_ret, alpha=0.08, linewidth=0.6)
    l2, = ax_ret.plot(ep_x, ret_roll, color=color_ret, linewidth=2.0, linestyle="--", label="Cumulative return (50-ep avg)")
    ax_ret.set_ylabel("Cumulative Return", color=color_ret)
    ax_ret.tick_params(axis="y", labelcolor=color_ret)

    ax_prog.set_title(f"{title}: Progress and Cumulative Return")
    ax_prog.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="lower right", frameon=True)

    plt.tight_layout()
    if events:  # APRES tight_layout : mesure pixel exacte des etiquettes
        add_event_markers(ax_prog, train_ep, events)
    fig.savefig(os.path.join(out_dir, f"learning_curves_{tag}.pdf"))
    fig.savefig(os.path.join(out_dir, f"learning_curves_{tag}.png"), dpi=300)
    plt.close(fig)


def plot_lap_times(episodes, tag, title, out_dir, events=None):
    train_ep = episodes[episodes["phase"] == "train"].copy().reset_index(drop=True)
    train_ep["ep_idx"] = np.arange(1, len(train_ep) + 1)
    fin = train_ep[train_ep["finished"] == 1].copy()

    if len(fin) == 0:
        print(f"[Info] Aucun tour terminé pour {tag}, graphique lap_times ignoré.")
        return

    fin["rolling_med"] = fin["lap_time_s"].rolling(window=20, min_periods=1).median()
    under_100 = fin[fin["lap_time_s"] <= 100.0]["lap_time_s"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0))

    ax1.scatter(fin["ep_idx"], fin["lap_time_s"], color="#6495ED", alpha=0.35, s=14, label="Completed laps")
    ax1.plot(fin["ep_idx"], fin["rolling_med"], color="#004A99", linewidth=1.8, label="20-lap rolling median")
    ax1.axhline(HUMAN_RECORD_S, color="#D9534F", linestyle="--", linewidth=1.4, label=f"Human reference ({HUMAN_RECORD_S:.1f} s)")
    ax1.set_yscale("log")
    ax1.set_xlabel("Training Episode")
    ax1.set_ylabel("Lap Time (s, log scale)")
    ax1.set_title(f"{title}: Lap Time Evolution")
    ax1.legend(loc="lower left", frameon=True)

    if len(under_100) > 0:
        ax2.hist(under_100, bins=25, color="#4682B4", edgecolor="white", alpha=0.85)
        med_val = under_100.median()
        ax2.axvline(med_val, color="#004A99", linestyle="-.", linewidth=1.5, label=f"Median ({med_val:.2f} s)")
        ax2.axvline(HUMAN_RECORD_S, color="#D9534F", linestyle="--", linewidth=1.4, label=f"Human reference ({HUMAN_RECORD_S:.1f} s)")
        ax2.legend(loc="upper right", frameon=True)
    ax2.set_xlabel("Lap Time (s)")
    ax2.set_ylabel("Count")
    ax2.set_title("Distribution of Laps Under 100 s")

    plt.tight_layout()
    if events:  # APRES tight_layout : mesure pixel exacte des etiquettes
        add_event_markers(ax1, train_ep, events, fontsize=6.0)
    fig.savefig(os.path.join(out_dir, f"lap_times_{tag}.pdf"))
    fig.savefig(os.path.join(out_dir, f"lap_times_{tag}.png"), dpi=300)
    plt.close(fig)


def plot_failure_analysis(episodes, tag, title, out_dir):
    train_inc = episodes[(episodes["phase"] == "train") & (episodes["finished"] == 0)].copy()
    if len(train_inc) == 0:
        return

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bins = np.linspace(0.0, 100.0, 51)
    ax.hist(train_inc["final_progress"] * 100.0, bins=bins, color="#D9534F", edgecolor="white", alpha=0.85)
    ax.set_yscale("log")
    ax.set_xlabel("Track Progress at Failure (%)")
    ax.set_ylabel("Incomplete Episodes (log scale)")
    ax.set_title(f"{title}: Failure Localization Along Track (n = {len(train_inc)})")
    ax.set_xlim(0, 100)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"failure_analysis_{tag}.pdf"))
    fig.savefig(os.path.join(out_dir, f"failure_analysis_{tag}.png"), dpi=300)
    plt.close(fig)


def plot_trajectory_convergence(episodes, steps_df, tag, title, out_dir):
    if steps_df is None or len(steps_df) == 0:
        return

    train_fin = episodes[(episodes["phase"] == "train") & (episodes["finished"] == 1)].reset_index(drop=True)
    eval_fin = episodes[(episodes["phase"] == "eval") & (episodes["finished"] == 1)].reset_index(drop=True)
    all_fin = eval_fin if len(eval_fin) > 0 else train_fin
    if len(all_fin) == 0:
        return

    # 1. Télémétrie du tour record
    best_ep = all_fin.loc[all_fin["lap_time_s"].idxmin()]
    rec_steps = steps_df[
        (steps_df["phase"] == best_ep["phase"]) &
        (steps_df["session"] == best_ep["session"]) &
        (steps_df["episode"] == best_ep["episode"])
    ].copy()

    if len(rec_steps) > 0:
        gas_p = np.clip((rec_steps["gas"] + 1.0) / 2.0, 0.0, 1.0) if rec_steps["gas"].min() < -0.05 else rec_steps["gas"]
        brk_p = np.clip((rec_steps["brake"] + 1.0) / 2.0, 0.0, 1.0) if rec_steps["brake"].min() < -0.05 else rec_steps["brake"]
        prog_p = rec_steps["progress"] * 100.0

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8.5, 6.5), sharex=True)
        ax1.plot(prog_p, rec_steps["speed_kmh"], color="#004A99", linewidth=1.7)
        ax1.set_ylabel("Speed (km/h)")
        ax1.set_title(f"{title}: Record Lap Telemetry ({best_ep['lap_time_s']:.2f} s, Max: {best_ep['max_speed_kmh']:.1f} km/h)")

        ax2.plot(prog_p, gas_p, color="#2E8B57", linewidth=1.4, label="Throttle")
        ax2.plot(prog_p, brk_p, color="#D9534F", linewidth=1.4, label="Brake")
        ax2.set_ylabel("Pedal Input")
        ax2.set_ylim(-0.08, 1.12)
        ax2.legend(loc="center right", frameon=True)

        ax3.plot(prog_p, rec_steps["steer"], color="#4B0082", linewidth=1.3)
        ax3.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
        ax3.set_ylabel("Steering [-1, 1]")
        ax3.set_xlabel("Track Progress (%)")
        ax3.set_ylim(-1.12, 1.12)

        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, f"record_telemetry_{tag}.pdf"))
        fig.savefig(os.path.join(out_dir, f"record_telemetry_{tag}.png"), dpi=300)
        plt.close(fig)

    # 2. Preuve de convergence spatiale (début vs politique convergée)
    if len(train_fin) >= 10:
        k = min(20, max(5, len(train_fin) // 4))
        early_eps = train_fin.iloc[:k]
        final_eps = eval_fin.iloc[-k:] if len(eval_fin) >= 5 else train_fin.iloc[-k:]

        def spatial_stats(ep_sub, n_bins=200):
            m = steps_df.merge(ep_sub[["phase", "session", "episode"]], on=["phase", "session", "episode"], how="inner").copy()
            bins = np.linspace(0.0, 1.0, n_bins + 1)
            centers = 0.5 * (bins[:-1] + bins[1:]) * 100.0
            m["bin"] = np.digitize(m["progress"], bins) - 1
            m = m[(m["bin"] >= 0) & (m["bin"] < n_bins)]
            g = m.groupby("bin")
            return (
                centers,
                g["speed_kmh"].mean().reindex(range(n_bins)).interpolate().values,
                g["speed_kmh"].std().reindex(range(n_bins)).fillna(0.0).values,
                g["steer"].mean().reindex(range(n_bins)).interpolate().values,
                g["steer"].std().reindex(range(n_bins)).fillna(0.0).values,
            )

        xe, sp_me, sp_se, st_me, st_se = spatial_stats(early_eps)
        xf, sp_mf, sp_sf, st_mf, st_sf = spatial_stats(final_eps)

        print(f"Convergence spatiale ({tag}) | Std vitesse : {np.nanmean(sp_se):.2f} -> {np.nanmean(sp_sf):.2f} km/h | Std volant : {np.nanmean(st_se):.3f} -> {np.nanmean(st_sf):.3f}")

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 5.6), sharex=True)
        ax1.plot(xe, sp_me, color="#E67E22", linewidth=1.3, label=f"Early completed laps (n={len(early_eps)})")
        ax1.fill_between(xe, sp_me - sp_se, sp_me + sp_se, color="#E67E22", alpha=0.22)
        ax1.plot(xf, sp_mf, color="#004A99", linewidth=1.7, label=f"Converged policy (n={len(final_eps)})")
        ax1.fill_between(xf, sp_mf - sp_sf, sp_mf + sp_sf, color="#004A99", alpha=0.25)
        ax1.set_ylabel("Speed (km/h)")
        ax1.set_title(f"{title}: Spatial Trajectory Convergence (Mean +/- 1 Std Dev)")
        ax1.legend(loc="lower right", frameon=True)

        ax2.plot(xe, st_me, color="#E67E22", linewidth=1.2, alpha=0.85, label="Early steering profile")
        ax2.fill_between(xe, st_me - st_se, st_me + st_se, color="#E67E22", alpha=0.20)
        ax2.plot(xf, st_mf, color="#2E8B57", linewidth=1.6, label="Converged steering profile")
        ax2.fill_between(xf, st_mf - st_sf, st_mf + st_sf, color="#2E8B57", alpha=0.25)
        ax2.axhline(0.0, color="gray", linewidth=0.8, linestyle=":")
        ax2.set_ylabel("Steering [-1, 1]")
        ax2.set_xlabel("Track Progress (%)")
        ax2.set_ylim(-1.1, 1.1)
        ax2.legend(loc="upper right", frameon=True)

        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, f"trajectory_convergence_{tag}.pdf"))
        fig.savefig(os.path.join(out_dir, f"trajectory_convergence_{tag}.png"), dpi=300)
        plt.close(fig)


def plot_multi_network_comparison(run_entries, out_dir, speed_scale=3.6):
    """Superpose la progression finale et le temps au tour médian sur un axe X commun en millions de pas."""
    palette = ["#004A99", "#2E8B57", "#D9534F", "#8E44AD"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.6, 5.8), sharex=True)

    for idx, (path, run_name, label) in enumerate(run_entries):
        df = load_episodes(path, run_name=run_name or None, speed_scale=speed_scale)
        train_ep = df[df["phase"] == "train"].copy().reset_index(drop=True)
        steps_m = train_ep["cum_steps"] / 1e6
        color = palette[idx % len(palette)]

        prog_roll = train_ep["final_progress"].rolling(window=50, min_periods=1).mean() * 100.0
        ax1.plot(steps_m, prog_roll, color=color, linewidth=1.9, label=label)

        fin = train_ep[train_ep["finished"] == 1].copy()
        if len(fin) > 0:
            fin_steps_m = fin["cum_steps"] / 1e6
            lap_roll = fin["lap_time_s"].rolling(window=20, min_periods=1).median()
            ax2.plot(fin_steps_m, lap_roll, color=color, linewidth=1.9, label=label)

    ax1.set_ylabel("Final Progress (%)")
    ax1.set_title("Multi-Architecture Sample Efficiency Comparison (Common Step Axis)")
    ax1.set_ylim(-5, 105)
    ax1.legend(loc="lower right", frameon=True)

    ax2.axhline(HUMAN_RECORD_S, color="black", linestyle="--", linewidth=1.3, label=f"Human reference ({HUMAN_RECORD_S:.1f} s)")
    ax2.set_yscale("log")
    ax2.set_ylabel("Median Lap Time (s)")
    ax2.set_xlabel("Cumulative Environment Steps (Millions)")
    ax2.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, "comparison_overlaid_steps.pdf"))
    fig.savefig(os.path.join(out_dir, "comparison_overlaid_steps.png"), dpi=300)
    plt.close(fig)
    print(f"[OK] Figure comparative enregistrée : {os.path.join(out_dir, 'comparison_overlaid_steps.pdf')}")


def main():
    parser = argparse.ArgumentParser(description="Analyseur unifié des fichiers episodes.csv et steps.csv.")
    parser.add_argument("--dir", default=SCRIPT_DIR, help="Dossier contenant episodes.csv et steps.csv (défaut : dossier du script)")
    parser.add_argument("--run", default=None, help="Nom exact du run à analyser (détecté automatiquement si omis)")
    parser.add_argument("--tag", default=None, help="Préfixe des fichiers générés (ex. latefusion)")
    parser.add_argument("--title", default=None, help="Titre affiché sur les graphiques")
    parser.add_argument("--out", default=os.path.join(SCRIPT_DIR, "figures"), help="Dossier de sortie des figures")
    parser.add_argument("--skip-steps", action="store_true", help="Ignore steps.csv (plus rapide)")
    parser.add_argument("--speed-already-kmh", action="store_true", help="Ne pas multiplier speed par 3.6")
    parser.add_argument("--events", default=None, help="CSV d'evenements (session,label) a marquer sur les courbes")
    parser.add_argument("--compare", nargs="+", help="Liste de 'chemin_episodes.csv:run_name:Label' à superposer")
    args = parser.parse_args()

    speed_scale = 1.0 if args.speed_already_kmh else 3.6
    os.makedirs(args.out, exist_ok=True)

    if args.compare:
        entries = []
        for spec in args.compare:
            parts = spec.split(":")
            if len(parts) < 3:
                raise ValueError(f"Format --compare invalide : '{spec}'. Attendu 'episodes.csv:run_name:Label'")
            entries.append((parts[0], parts[1], ":".join(parts[2:])))
        plot_multi_network_comparison(entries, args.out, speed_scale=speed_scale)
        return

    ep_path = os.path.join(args.dir, "episodes.csv")
    st_path = None if args.skip_steps else os.path.join(args.dir, "steps.csv")

    if not os.path.exists(ep_path):
        raise FileNotFoundError(f"episodes.csv introuvable dans : {args.dir}")

    all_ep_raw = pd.read_csv(ep_path)
    available_runs = list(all_ep_raw["run"].dropna().unique())
    runs_to_process = [args.run] if args.run else available_runs

    print(f"[Info] Dossier lu : {args.dir}")
    print(f"[Info] Runs détectés : {runs_to_process}")

    for r_name in runs_to_process:
        tag = args.tag if (args.tag and len(runs_to_process) == 1) else slugify(r_name)
        title = args.title if (args.title and len(runs_to_process) == 1) else str(r_name)

        episodes_df = load_episodes(ep_path, run_name=r_name, speed_scale=speed_scale)

        # Episodes dont steps.csv a reellement besoin (record + convergence spatiale)
        tr_fin = episodes_df[(episodes_df["phase"] == "train") & (episodes_df["finished"] == 1)]
        ev_fin = episodes_df[(episodes_df["phase"] == "eval") & (episodes_df["finished"] == 1)]
        all_fin = ev_fin if len(ev_fin) > 0 else tr_fin
        needed = set()
        if len(all_fin) > 0:
            b = all_fin.loc[all_fin["lap_time_s"].idxmin()]
            needed.add((b["phase"], b["session"], int(b["episode"])))
        if len(tr_fin) >= 10:
            k = min(20, max(5, len(tr_fin) // 4))
            final_src = ev_fin if len(ev_fin) >= 5 else tr_fin
            for sub in (tr_fin.iloc[:k], final_src.iloc[-k:]):
                for _, row in sub.iterrows():
                    needed.add((row["phase"], row["session"], int(row["episode"])))

        steps_df = load_steps_optimized(st_path, run_name=r_name, speed_scale=speed_scale, needed=needed or None)

        events = load_events(args.events)
        compute_and_save_summary(episodes_df, tag, title, args.out)
        plot_learning_curves(episodes_df, tag, title, args.out, events=events)
        plot_lap_times(episodes_df, tag, title, args.out, events=events)
        plot_failure_analysis(episodes_df, tag, title, args.out)
        plot_trajectory_convergence(episodes_df, steps_df, tag, title, args.out)

    if len(runs_to_process) > 1:
        entries = [(ep_path, r, str(r)) for r in runs_to_process]
        plot_multi_network_comparison(entries, args.out, speed_scale=speed_scale)


if __name__ == "__main__":
    main()