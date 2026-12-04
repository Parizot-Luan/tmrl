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


def add_event_markers(ax, train_ep, events, fontsize=6.5, max_bands=4):
    """Lignes verticales + etiquettes VERTICALES sous le graphique.

    A appeler APRES tight_layout(). Chaque etiquette est ecrite verticalement
    (rotation 90) SOUS l'axe X, alignee sur sa ligne pointillee, comme une
    legende d'axe. La position est corrigee par mesure reelle du rendu (le
    texte ne peut donc ni remonter dans le graphique, ni toucher les
    graduations, ni etre coupe) ; les etiquettes trop proches sont decalees
    dans des bandes horizontales sans chevauchement, et la marge basse est
    agrandie automatiquement. Fonctionne a l'identique pour le PDF et le PNG.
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
    from matplotlib.font_manager import FontProperties
    prop = FontProperties(size=fontsize)

    # 1) estimation de la longueur des textes (pour reserver la marge basse)
    est = [renderer_measure(fig, ax, lab, prop) for _, lab in items]  # (w_px, h_px) verticaux
    max_len_est = max(h for _, h in est)  # texte vertical : longueur = hauteur de la boite

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_bb = ax.get_window_extent(renderer)
    ax_y0_px = ax_bb.y0
    y_ref_px = axis_bottom_refs_px(ax, renderer)
    dist_ticks = max(ax_y0_px - y_ref_px, 0.0)          # axe -> bas des graduations/label

    # 2) reserve la place de la bande sous le graphique (agrandit la figure si besoin)
    #    important : desactive le moteur de layout (tight_layout) qui sinon recalcule
    #    les marges a chaque draw et ecraserait subplots_adjust
    try:
        if fig.get_layout_engine() is not None:
            fig.set_layout_engine("none")
    except AttributeError:
        pass
    needed_px = dist_ticks + 5.0 + max_len_est * 1.15 + 10.0
    fig_h_px = fig.get_figheight() * fig.dpi
    need_frac = needed_px / fig_h_px
    if need_frac > 0.40:  # on agrandit la figure plutot que d'ecraser le graphique
        extra_in = (need_frac - 0.40) * fig.get_figheight()
        fig.set_figheight(fig.get_figheight() + extra_in)
        need_frac = 0.40
    fig.subplots_adjust(bottom=min(need_frac, 0.42))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_bb = ax.get_window_extent(renderer)
    ax_w_px = max(ax_bb.width, 1.0)
    ax_h_px = max(ax_bb.height, 1.0)
    y_ref_px = axis_bottom_refs_px(ax, renderer)
    y_target_px = y_ref_px - 5.0                        # haut voulu des etiquettes

    xmin, xmax = ax.get_xlim()
    span = max(xmax - xmin, 1e-9)

    # 3) placement brut (bande 0), puis mesure reelle de chaque boite rendue
    step_px = max(w for w, _ in est) + 7.0              # decalage horizontal entre bandes
    step_frac = step_px / ax_w_px
    texts = []
    for ep, label in items:
        xf_frac = (ep - xmin) / span
        t = ax.text(xf_frac, -0.02, label, transform=ax.transAxes, rotation=90,
                    fontsize=fontsize, color="#303030", ha="center", va="top",
                    zorder=6, clip_on=False)
        texts.append((ep, label, xf_frac, t))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    sizes = [t.get_window_extent(renderer) for _, _, _, t in texts]

    # 4) repartition en bandes sans chevauchement (largeurs reelles mesurees)
    band_used = [[] for _ in range(max_bands)]
    for (ep, label, xf_frac, t), bb in zip(texts, sizes):
        half = bb.width / 2.0
        xc = xf_frac * ax_w_px
        b = None
        for k in range(max_bands):
            x0 = xc + k * step_px - half
            x1 = xc + k * step_px + half
            if all(x1 <= u0 - 5.0 or x0 >= u1 + 5.0 for u0, u1 in band_used[k]):
                b = k
                break
        if b is None:
            b = max_bands - 1
        band_used[b].append((xc + b * step_px - half, xc + b * step_px + half))
        t.set_position((xf_frac + b * step_frac, t.get_position()[1]))

    # 5) correction exacte : le HAUT de chaque etiquette a y_target_px (sous les graduations)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for _, _, _, t in texts:
        bb = t.get_window_extent(renderer)
        delta_frac = (bb.y1 - y_target_px) / ax_h_px
        px, py = t.get_position()
        t.set_position((px, py - delta_frac))

    # 6) auto-controle final : pas de coupe, pas de collision entre etiquettes
    #    ni avec les graduations / label de l'axe
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    refs = [r for r in ax.get_xticklabels() + [ax.xaxis.label] if r.get_text()]
    ref_bbs = [r.get_window_extent(renderer) for r in refs]
    bbs = [t.get_window_extent(renderer) for _, _, _, t in texts]
    for (ep, label, _, t), bb in zip(texts, bbs):
        if bb.y0 < 0:
            print(f"[Warn] etiquette d'evenement coupee par le bord de la figure: '{label}'")
        for rb, r in zip(ref_bbs, refs):
            if bb.overlaps(rb):
                print(f"[Warn] etiquette '{label}' chevauche '{r.get_text()}'")
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            if bbs[i].overlaps(bbs[j]):
                print(f"[Warn] etiquettes d'evenements qui se chevauchent: "
                      f"'{texts[i][1]}' / '{texts[j][1]}'")
    return len(items)


def renderer_measure(fig, ax, label, prop):
    """Mesure (largeur, hauteur) en px d'un label vertical, via un texte temporaire."""
    t = ax.text(0.5, 0.5, label, rotation=90, fontsize=prop.get_size(),
                transform=ax.transAxes, alpha=0.0)
    fig.canvas.draw()
    bb = t.get_window_extent(fig.canvas.get_renderer())
    t.remove()
    return bb.width, bb.height


def axis_bottom_refs_px(ax, renderer):
    """Y (px) du bas des graduations X et du label de l'axe (le plus bas des deux)."""
    y_ref = None
    for t in ax.get_xticklabels():
        bb = t.get_window_extent(renderer)
        if bb.width > 0 or bb.height > 0:
            y_ref = bb.y0 if y_ref is None else min(y_ref, bb.y0)
    if ax.xaxis.label.get_text():
        bb = ax.xaxis.label.get_window_extent(renderer)
        y_ref = bb.y0 if y_ref is None else min(y_ref, bb.y0)
    if y_ref is None:
        y_ref = ax.get_window_extent(renderer).y0
    return y_ref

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

    fig, ax_prog = plt.subplots(figsize=(8.6, 5.2 if events else 4.2))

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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 5.0 if events else 4.0))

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


def plot_trajectory_convergence(episodes, steps_df, tag, title, out_dir, converge_before=None):
    """converge_before : numero d'episode (int) AVANT lequel prendre les tours
    "converges" (ex. 6033 = premier episode de la session 'Aggr. reward test'),
    ou identifiant de session (str) : les tours converges sont les derniers tours
    finis d'entrainement situes AVANT le debut de cette session."""
    if steps_df is None or len(steps_df) == 0:
        return

    train_fin = episodes[(episodes["phase"] == "train") & (episodes["finished"] == 1)].reset_index(drop=True)
    eval_fin = episodes[(episodes["phase"] == "eval") & (episodes["finished"] == 1)].reset_index(drop=True)
    all_fin = eval_fin if len(eval_fin) > 0 else train_fin
    if len(all_fin) == 0:
        return

    cutoff = None
    cutoff_label = None
    if converge_before is not None:
        v = str(converge_before)
        if v.isdigit():
            cutoff = int(v)
        else:
            tr_all = episodes[episodes["phase"] == "train"].reset_index(drop=True)
            rows = tr_all[tr_all["session"] == v]
            if len(rows) == 0:
                print(f"[Warn] --converge-before : session '{v}' absente des episodes train, ignore.")
            else:
                cutoff = int(rows.index[0]) + 1
        if cutoff is not None:
            pool = train_fin[train_fin.index + 1 < cutoff]
            if len(pool) == 0:
                print(f"[Warn] --converge-before : aucun tour fini avant l'episode {cutoff}, ignore.")
                cutoff = None
            else:
                cutoff_label = f"before ep {cutoff}"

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
        if cutoff is not None:
            final_eps = pool.iloc[-k:]
        else:
            final_eps = eval_fin.iloc[-k:] if len(eval_fin) >= 5 else train_fin.iloc[-k:]

        # exclut les tours avec collision (rattrapages = profils atypiques)
        # si l'echantillon reste suffisant ; les compteurs affiches dans la
        # legende restent ceux selectionnes AVANT filtrage (n selectionne)
        n_early_disp, n_final_disp = len(early_eps), len(final_eps)
        if "collisions" in train_fin.columns:
            for name in ("early_eps", "final_eps"):
                sub = locals()[name]
                clean = sub[sub["collisions"] == 0]
                if len(clean) >= 5:
                    locals()[name] = clean

        def spatial_stats(ep_sub, n_bins=200):
            """Stats robustes par tranche de piste : MEDIANE + intervalle interquartile
            (25-75 %) + lissage median sur 5 tranches pour l'affichage. La moyenne ±
            1 ecart-type etait dominee par quelques tours atypiques (rattrapages,
            tours lents), ce qui rendait la courbe 'convergee' bruitee."""
            m = steps_df.merge(ep_sub[["phase", "session", "episode"]], on=["phase", "session", "episode"], how="inner").copy()
            bins = np.linspace(0.0, 1.0, n_bins + 1)
            centers = 0.5 * (bins[:-1] + bins[1:]) * 100.0
            m["bin"] = np.digitize(m["progress"], bins) - 1
            m = m[(m["bin"] >= 0) & (m["bin"] < n_bins)]
            g = m.groupby("bin")

            def robust(col):
                med = g[col].median().reindex(range(n_bins)).interpolate(limit=8).ffill().bfill()
                q1 = g[col].quantile(0.25).reindex(range(n_bins)).interpolate(limit=8).ffill().bfill()
                q3 = g[col].quantile(0.75).reindex(range(n_bins)).interpolate(limit=8).ffill().bfill()
                smooth = lambda s: s.rolling(5, center=True, min_periods=1).median().values
                return smooth(med), smooth(q1), smooth(q3)

            sp_m, sp_lo, sp_hi = robust("speed_kmh")
            st_m, st_lo, st_hi = robust("steer")
            return centers, sp_m, sp_lo, sp_hi, st_m, st_lo, st_hi

        xe, sp_me, sp_mlo, sp_mhi, st_me, st_mlo, st_mhi = spatial_stats(early_eps)
        xf, sp_mf, sp_flo, sp_fhi, st_mf, st_flo, st_fhi = spatial_stats(final_eps)

        print(f"Convergence spatiale ({tag}) | Median vitesse : {np.nanmean(sp_me):.2f} -> {np.nanmean(sp_mf):.2f} km/h | Median volant IQR : {np.nanmean(st_mhi - st_mlo):.3f} -> {np.nanmean(st_fhi - st_flo):.3f}")

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 5.6), sharex=True)
        ax1.plot(xe, sp_me, color="#E67E22", linewidth=1.3, label=f"Early completed laps (n={n_early_disp})")
        ax1.fill_between(xe, sp_mlo, sp_mhi, color="#E67E22", alpha=0.22)
        conv_label = f"Converged policy (n={n_final_disp})"
        if cutoff_label is not None:
            conv_label = f"Converged policy (n={n_final_disp}, {cutoff_label})"
        ax1.plot(xf, sp_mf, color="#004A99", linewidth=1.7, label=conv_label)
        ax1.fill_between(xf, sp_flo, sp_fhi, color="#004A99", alpha=0.25)
        ax1.set_ylabel("Speed (km/h)")
        ax1.set_title(f"{title}: Spatial Trajectory Convergence (Median, 25-75% Band)")
        ax1.legend(loc="lower right", frameon=True)

        ax2.plot(xe, st_me, color="#E67E22", linewidth=1.2, alpha=0.85, label="Early steering profile")
        ax2.fill_between(xe, st_mlo, st_mhi, color="#E67E22", alpha=0.20)
        ax2.plot(xf, st_mf, color="#2E8B57", linewidth=1.6, label="Converged steering profile")
        ax2.fill_between(xf, st_flo, st_fhi, color="#2E8B57", alpha=0.25)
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
    parser.add_argument("--converge-before", default=None, help="Figure de convergence : numero d'episode (ex. 6033) ou session (ex. 20261129_005431) ; les tours 'converges' sont les derniers tours finis AVANT ce point, au lieu des derniers tours d'eval.")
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

        # cutoff pour la convergence spatiale (numero d'episode de train, base 1)
        converge_cutoff = None
        if args.converge_before:
            tr_all = episodes_df[episodes_df["phase"] == "train"].reset_index(drop=True)
            v = str(args.converge_before)
            if v.isdigit():
                converge_cutoff = int(v)
            else:
                rows = tr_all[tr_all["session"] == v]
                if len(rows) > 0:
                    converge_cutoff = int(rows.index[0]) + 1

        needed = set()
        if len(all_fin) > 0:
            b = all_fin.loc[all_fin["lap_time_s"].idxmin()]
            needed.add((b["phase"], b["session"], int(b["episode"])))
        if len(tr_fin) >= 10:
            k = min(20, max(5, len(tr_fin) // 4))
            if converge_cutoff is not None:
                tr_fin_r = tr_fin.reset_index(drop=True)
                sub_final = tr_fin_r[tr_fin_r.index + 1 < converge_cutoff].iloc[-k:]
                subs = (tr_fin_r.iloc[:k], sub_final)
            else:
                final_src = ev_fin if len(ev_fin) >= 5 else tr_fin
                subs = (tr_fin.iloc[:k], final_src.iloc[-k:])
            for sub in subs:
                for _, row in sub.iterrows():
                    needed.add((row["phase"], row["session"], int(row["episode"])))

        steps_df = load_steps_optimized(st_path, run_name=r_name, speed_scale=speed_scale, needed=needed or None)

        events = load_events(args.events)
        compute_and_save_summary(episodes_df, tag, title, args.out)
        plot_learning_curves(episodes_df, tag, title, args.out, events=events)
        plot_lap_times(episodes_df, tag, title, args.out, events=events)
        plot_failure_analysis(episodes_df, tag, title, args.out)
        plot_trajectory_convergence(episodes_df, steps_df, tag, title, args.out,
                                    converge_before=args.converge_before)

    if len(runs_to_process) > 1:
        entries = [(ep_path, r, str(r)) for r in runs_to_process]
        plot_multi_network_comparison(entries, args.out, speed_scale=speed_scale)


if __name__ == "__main__":
    main()