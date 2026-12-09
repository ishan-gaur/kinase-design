"""Activity-associated mutations and their carrier clades in the guided-library tree."""

from __future__ import annotations

import shutil
import subprocess
import textwrap
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from Bio import Phylo
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
from scipy.linalg import cho_factor, cho_solve, eigh, svd
from scipy.stats import false_discovery_control

from .constants import DATA_DIR


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
EPHB1_OFFSET = 602  # Construct position 1 is EphB1 residue 602.
LIBRARY_COLORS = {"pMPNN": "#d62728", "F2S": "#e6b800", "Guided": "#2764c4", "WT": "#666666"}


def load_paper_tips() -> pl.DataFrame:
    """Match the paper's one-tip-per-sequence tree to its measured activities."""
    tips = pl.read_csv(DATA_DIR / "guided_tree_tips.csv")
    wild_type = "".join((DATA_DIR / "wt.fasta").read_text().splitlines()[1:])
    if tips.filter(pl.col("source") == "WT")["sequence"].to_list() != [wild_type]:
        raise ValueError("The reference tree has a different wild-type sequence")

    combis = pl.read_csv(DATA_DIR / "combis.csv")
    wt_rows = combis.filter(pl.col("variant") == wild_type)
    wt_reference = wt_rows["rate"].mean() / wt_rows["concentration"].mean()
    combi_activity = (
        combis.with_columns(
            (pl.col("rate") / pl.col("concentration") / wt_reference).alias("activity_wt")
        )
        .group_by("variant")
        .agg(pl.col("activity_wt").mean(), pl.col("model").first())
    )
    guided_activity = pl.read_csv(DATA_DIR / "guided_paper_activity.csv")
    expected_sources = {
        "pMPNN": set(combi_activity.filter(pl.col("model") == "mpnn")["variant"]) - {wild_type},
        "F2S": set(combi_activity.filter(pl.col("model") == "f2s")["variant"]) - {wild_type},
        "Guided": set(pl.read_csv(DATA_DIR / "guided.csv")["variant"]) - {wild_type},
    }
    for source, expected in expected_sources.items():
        observed = set(tips.filter(pl.col("source") == source)["sequence"])
        if observed != expected:
            raise ValueError(f"The {source} sequences differ from the reference tree")
    if set(guided_activity["variant"]) - {wild_type} != expected_sources["Guided"]:
        raise ValueError("The paper's guided activity table differs from guided.csv")

    activity = dict(zip(combi_activity["variant"], combi_activity["activity_wt"]))
    activity.update(zip(guided_activity["variant"], guided_activity["activity_wt"]))
    activity[wild_type] = 1.0
    return tips.with_columns(
        pl.col("sequence").replace_strict(activity).cast(pl.Float64).alias("activity_wt")
    )


def mutation_features(tips: pl.DataFrame) -> tuple[np.ndarray, pl.DataFrame, np.ndarray]:
    """Encode full OHE differences from WT and every observed mutant-minus-WT contrast."""
    designs = tips.filter(pl.col("source") != "WT")
    wild_type = tips.filter(pl.col("source") == "WT")["sequence"].item()
    sequence_array = np.array([list(sequence) for sequence in designs["sequence"]])
    amino_acid_index = {amino_acid: index for index, amino_acid in enumerate(AMINO_ACIDS)}
    sequence_ids = np.vectorize(amino_acid_index.__getitem__)(sequence_array)
    wt_ids = np.array([amino_acid_index[amino_acid] for amino_acid in wild_type])
    full_features = np.eye(20)[sequence_ids].reshape(len(designs), -1)
    full_features -= np.eye(20)[wt_ids].reshape(1, -1)
    active_columns = np.flatnonzero(np.any(full_features != 0, axis=0))
    column_lookup = {column: index for index, column in enumerate(active_columns)}
    features = full_features[:, active_columns]

    rows = []
    contrasts = []
    for position, wt_amino_acid in enumerate(wild_type):
        for mutant in sorted(set(sequence_array[:, position]) - {wt_amino_acid}):
            contrast = np.zeros(len(active_columns))
            contrast[column_lookup[position * 20 + amino_acid_index[mutant]]] = 1
            contrast[column_lookup[position * 20 + amino_acid_index[wt_amino_acid]]] = -1
            contrasts.append(contrast)
            rows.append({
                "mutation": f"{wt_amino_acid}{position + EPHB1_OFFSET}{mutant}",
                "construct_position": position + 1,
                "mutant_aa": mutant,
                "n_mutant": int(np.sum(sequence_array[:, position] == mutant)),
                "n_wt": int(np.sum(sequence_array[:, position] == wt_amino_acid)),
            })
    return features, pl.DataFrame(rows), np.array(contrasts)


def select_ridge_penalty(kernel: np.ndarray, activity: np.ndarray) -> tuple[float, pl.DataFrame]:
    """Select alpha by analytic sequence-level leave-one-out squared error."""
    n_sequences = len(activity)
    centered = kernel - kernel.mean(axis=0) - kernel.mean(axis=1)[:, None] + kernel.mean()
    eigenvalues, eigenvectors = eigh(centered, check_finite=False)
    eigenvalues = np.maximum(eigenvalues, 0)
    alphas = np.logspace(-5, 5, 101)
    for _ in range(3):
        shrinkage = eigenvalues[:, None] / (eigenvalues[:, None] + alphas)
        fitted = activity.mean() + eigenvectors @ (
            shrinkage * (eigenvectors.T @ (activity - activity.mean()))[:, None]
        )
        leverage = 1 / n_sequences + (eigenvectors**2) @ shrinkage
        held_out = activity[:, None] - (activity[:, None] - fitted) / np.maximum(
            1 - leverage, 1e-12
        )
        mse = np.mean((held_out - activity[:, None]) ** 2, axis=0)
        best = int(mse.argmin())
        if 0 < best < len(alphas) - 1:
            return float(alphas[best]), pl.DataFrame({"alpha": alphas, "loocv_mse": mse})
        alphas = np.logspace(np.log10(alphas[0]) - 2, np.log10(alphas[-1]) + 2, len(alphas) + 40)
    raise ValueError("The best ridge penalty remained at the search boundary")


def weighted_ridge(
    kernel: np.ndarray, activity: np.ndarray, counts: np.ndarray, alpha: float
) -> tuple[float, np.ndarray]:
    """Fit an unpenalized intercept and frequency-weighted ridge coefficients."""
    selected = np.flatnonzero(counts)
    weight = np.sqrt(counts[selected])
    weighted_kernel = kernel[np.ix_(selected, selected)] * weight[:, None] * weight[None, :]
    weighted_kernel.flat[::len(selected) + 1] += alpha
    solved = cho_solve(
        cho_factor(weighted_kernel, lower=True, check_finite=False),
        np.column_stack((weight * activity[selected], weight)),
        check_finite=False,
    )
    intercept = float(weight @ solved[:, 0] / (weight @ solved[:, 1]))
    dual = np.zeros(len(activity))
    dual[selected] = weight * (solved[:, 0] - intercept * solved[:, 1])
    return intercept, dual


def fit_mutation_model(
    tips: pl.DataFrame, *, bootstrap_replicates: int = 9999, seed: int = 20261007
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, float]]:
    """Fit pooled activity ridge and BY-adjusted stratified bootstrap mutation tests."""
    if bootstrap_replicates < 99:
        raise ValueError("Use at least 99 bootstrap replicates")
    designs = tips.filter(pl.col("source") != "WT")
    activity = designs["activity_wt"].to_numpy()
    features, mutation_table, contrasts = mutation_features(tips)
    kernel = features @ features.T
    alpha, penalty_curve = select_ridge_penalty(kernel, activity)
    intercept, dual = weighted_ridge(kernel, activity, np.ones(len(activity)), alpha)
    effects = contrasts @ features.T
    estimates = effects @ dual

    centered_features = features - features.mean(axis=0)
    _, singular_values, right_vectors = svd(centered_features, full_matrices=False)
    rank = int(np.sum(singular_values > singular_values.max() * 1e-10))
    projected = (contrasts @ right_vectors[:rank].T) @ right_vectors[:rank]
    relative_error = np.linalg.norm(contrasts - projected, axis=1) / np.linalg.norm(
        contrasts, axis=1
    )
    eligible = (
        (relative_error < 1e-8)
        & (mutation_table["n_mutant"].to_numpy() >= 5)
        & (mutation_table["n_wt"].to_numpy() >= 5)
    )

    rng = np.random.default_rng(seed)
    bootstrapped = np.empty((bootstrap_replicates, len(estimates)))
    sources = designs["source"].to_numpy()
    source_indices = [np.flatnonzero(sources == source) for source in ("pMPNN", "F2S", "Guided")]
    counts = np.zeros((bootstrap_replicates, len(activity)), dtype=np.int16)
    for indices in source_indices:
        counts[:, indices] = rng.multinomial(
            len(indices), np.full(len(indices), 1 / len(indices)), size=bootstrap_replicates
        )
    for replicate in range(bootstrap_replicates):
        _, replicate_dual = weighted_ridge(kernel, activity, counts[replicate], alpha)
        bootstrapped[replicate] = effects @ replicate_dual

    standard_error = bootstrapped.std(axis=0, ddof=1)
    deviation = np.abs((bootstrapped[:, eligible] - estimates[eligible]) / standard_error[eligible])
    threshold = np.abs(estimates[eligible] / standard_error[eligible])
    point_p = (1 + np.sum(deviation >= threshold, axis=0)) / (bootstrap_replicates + 1)
    all_p = np.ones(len(estimates))
    all_p[eligible] = point_p
    by_q = false_discovery_control(all_p, method="by")
    significant = eligible & (by_q < 0.05)
    mutation_table = mutation_table.with_columns(
        pl.Series("estimate", estimates),
        pl.Series("bootstrap_se", standard_error),
        pl.Series("estimable", relative_error < 1e-8),
        pl.Series("eligible", eligible),
        pl.Series("bootstrap_p", np.where(eligible, all_p, np.nan)),
        pl.Series("by_q", np.where(eligible, by_q, np.nan)),
        pl.Series("significant_by_05", significant),
    ).sort("by_q", "estimate", nulls_last=True)
    summary = {
        "alpha": alpha,
        "fitted_wt_activity": intercept,
        "n_sequences": len(activity),
        "n_features": features.shape[1],
        "n_tested": int(eligible.sum()),
        "n_significant": int(significant.sum()),
        "bootstrap_replicates": bootstrap_replicates,
        "seed": seed,
    }
    return mutation_table, penalty_curve, summary


def load_or_fit_tree(tips: pl.DataFrame, output_dir: Path, *, refit: bool = False):
    """Use the saved paper ML tree or infer LG+G4 with an installed IQ-TREE 3."""
    if refit:
        binary = shutil.which("iqtree3")
        if binary is None:
            raise FileNotFoundError("Install IQ-TREE 3 and put iqtree3 on PATH to refit the tree")
        alignment = output_dir / "alignment.fasta"
        alignment.write_text("".join(
            f">{row['tip_id']}\n{row['sequence']}\n" for row in tips.iter_rows(named=True)
        ))
        prefix = output_dir / "iqtree_ml"
        subprocess.run([
            binary, "-s", str(alignment), "--seqtype", "AA", "-m", "LG+G4",
            "-djc", "-T", "8", "--seed", "42", "--prefix", str(prefix),
        ], check=True)
        tree_path = prefix.with_suffix(".treefile")
    else:
        tree_path = DATA_DIR / "guided_tree_reference.nwk"
    tree = Phylo.read(tree_path, "newick")
    if {tip.name for tip in tree.get_terminals()} != set(tips["tip_id"]):
        raise ValueError("Tree tips do not match the measured sequences")
    tree.root_with_outgroup("WT")
    tree.ladderize()
    return tree


def mutation_ancestors(tree, tips: pl.DataFrame, significant: pl.DataFrame) -> pl.DataFrame:
    """Locate the least common ancestor of each mutant's observed carrier tips."""
    tip_rows = tips.to_dicts()
    records = []
    node_ids = {node: f"N{index:04d}" for index, node in enumerate(tree.find_clades())}
    y = {node: index for index, node in enumerate(tree.get_terminals())}
    for node in tree.find_clades(order="postorder"):
        if node.clades:
            y[node] = (y[node.clades[0]] + y[node.clades[-1]]) / 2
    for mutation in significant.iter_rows(named=True):
        position = mutation["construct_position"] - 1
        carriers = [
            row["tip_id"]
            for row in tip_rows
            if row["sequence"][position] == mutation["mutant_aa"]
        ]
        ancestor = tree.common_ancestor(carriers)
        records.append({
            "mutation": mutation["mutation"],
            "ancestor_id": node_ids[ancestor],
            "n_carriers": len(carriers),
            "clade_size": len(ancestor.get_terminals()),
            "carrier_fraction": len(carriers) / len(ancestor.get_terminals()),
            "estimate": mutation["estimate"],
            "by_q": mutation["by_q"],
        })
    if not records:
        return pl.DataFrame(schema={
            "label": pl.String, "mutation": pl.String, "ancestor_id": pl.String,
            "n_carriers": pl.Int64, "clade_size": pl.Int64,
            "carrier_fraction": pl.Float64, "estimate": pl.Float64, "by_q": pl.Float64,
        })
    node_by_id = {node_id: node for node, node_id in node_ids.items()}
    ordered_nodes = sorted(
        {row["ancestor_id"] for row in records}, key=lambda key: y[node_by_id[key]]
    )
    labels = dict(zip(ordered_nodes, "ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    return pl.DataFrame(records).with_columns(
        pl.col("ancestor_id").replace_strict(labels).alias("label")
    ).select("label", "mutation", "ancestor_id", "n_carriers", "clade_size",
             "carrier_fraction", "estimate", "by_q").sort("label", "mutation")


def plot_mutation_tree(tree, tips: pl.DataFrame, mutations: pl.DataFrame, ancestors: pl.DataFrame):
    """Draw the paper's branch-length tree with activity and mutation-count strips."""
    by_tip = {row["tip_id"]: row for row in tips.iter_rows(named=True)}
    terminal_nodes = tree.get_terminals()
    y = {node: float(index) for index, node in enumerate(terminal_nodes)}
    max_activity = {}
    for node in tree.find_clades(order="postorder"):
        if node.is_terminal():
            max_activity[node] = by_tip[node.name]["activity_wt"]
        else:
            y[node] = (y[node.clades[0]] + y[node.clades[-1]]) / 2
            max_activity[node] = max(max_activity[child] for child in node.clades)
    x = tree.depths()
    max_x = max(x.values())
    alpha = lambda value: float(0.04 + 0.96 * np.clip(value / 1.5, 0, 1) ** 1.7)
    segments = []
    colors = []
    for node in tree.find_clades():
        if node.clades:
            segments.append([(x[node], y[node.clades[0]]), (x[node], y[node.clades[-1]])])
            colors.append((0.125, 0.125, 0.125, alpha(max_activity[node])))
        for child in node.clades:
            segments.append([(x[node], y[child]), (x[child], y[child])])
            colors.append((0.125, 0.125, 0.125, alpha(max_activity[child])))

    significant_rows = mutations.filter(pl.col("significant_by_05")).to_dicts()
    positive = [row for row in significant_rows if row["estimate"] > 0]
    negative = [row for row in significant_rows if row["estimate"] < 0]
    green = LinearSegmentedColormap.from_list("positive", ["#f5f5f5", "#007f5f"])
    purple = LinearSegmentedColormap.from_list("negative", ["#f5f5f5", "#812a91"])
    node_by_id = {f"N{index:04d}": node for index, node in enumerate(tree.find_clades())}
    groups = defaultdict(list)
    for row in ancestors.iter_rows(named=True):
        groups[row["ancestor_id"]].append(row)
    ordered = sorted(groups, key=lambda node_id: y[node_by_id[node_id]])

    figure = plt.figure(figsize=(13, 11), layout="constrained")
    grid = figure.add_gridspec(1, 2, width_ratios=[1.05, 2.2])
    labels_ax = figure.add_subplot(grid[0, 0])
    tree_ax = figure.add_subplot(grid[0, 1])
    tree_ax.add_collection(LineCollection(segments, colors=colors, linewidths=0.45))
    node_list = list(tree.find_clades())
    tree_ax.scatter([x[node] for node in node_list], [y[node] for node in node_list],
                    s=2, c=[(0.07, 0.07, 0.07, alpha(max_activity[node])) for node in node_list])
    active = [node for node in terminal_nodes if max_activity[node] > 0.2 and node.name != "WT"]
    tree_ax.scatter([x[node] for node in active], [y[node] for node in active], s=4, c="black")
    for node in terminal_nodes:
        row = by_tip[node.name]
        positive_count = sum(
            row["sequence"][m["construct_position"] - 1] == m["mutant_aa"]
            for m in positive
        )
        negative_count = sum(
            row["sequence"][m["construct_position"] - 1] == m["mutant_aa"]
            for m in negative
        )
        tree_ax.plot([max_x * 1.04] * 2, [y[node] - 0.5, y[node] + 0.5],
                     lw=3, color=LIBRARY_COLORS[row["source"]], solid_capstyle="butt")
        tree_ax.plot([max_x * 1.09] * 2, [y[node] - 0.5, y[node] + 0.5],
                     lw=3, color=green(positive_count / 4), solid_capstyle="butt")
        tree_ax.plot([max_x * 1.14] * 2, [y[node] - 0.5, y[node] + 0.5],
                     lw=3, color=purple(negative_count / 8), solid_capstyle="butt")
    previous_label_y = -100.0
    previous_line_count = 0
    for node_id in ordered:
        node = node_by_id[node_id]
        badge = groups[node_id][0]["label"]
        label = textwrap.fill(
            f"{badge}  " + ", ".join(
                f"{item['mutation']} ({'+' if item['estimate'] > 0 else '−'})"
                for item in groups[node_id]
            ),
            width=30,
            subsequent_indent="   ",
        )
        line_count = label.count("\n") + 1
        label_y = max(y[node], previous_label_y + 4 * (previous_line_count + line_count) + 4)
        previous_label_y = label_y
        previous_line_count = line_count
        labels_ax.text(0.98, label_y, label, ha="right", va="center", fontsize=7)
        figure.add_artist(ConnectionPatch(
            xyA=(1, label_y), coordsA=labels_ax.transData,
            xyB=(x[node], y[node]), coordsB=tree_ax.transData,
            color="#777777", linewidth=0.4,
        ))
        tree_ax.text(
            x[node], y[node], badge, ha="center", va="center", fontsize=6,
            bbox={
                "boxstyle": "circle,pad=.2", "facecolor": "white",
                "edgecolor": "#333333", "lw": 0.5,
            },
        )
    for position, label in [(1.04, "Library"), (1.09, "+ count"), (1.14, "− count")]:
        tree_ax.text(max_x * position, -3, label, rotation=90, fontsize=7, ha="center")
    tree_ax.set_xlim(-0.01 * max_x, 1.17 * max_x)
    tree_ax.plot([max_x * 0.7, max_x * 0.7 + 0.05], [-12, -12], color="black", lw=1)
    tree_ax.text(max_x * 0.7 + 0.025, -16, "0.05 substitutions/site", ha="center", fontsize=7)
    tree_ax.set_ylim(len(terminal_nodes), -22)
    tree_ax.axis("off")
    labels_ax.set_ylim(tree_ax.get_ylim())
    labels_ax.axis("off")
    handles = [
        Line2D([], [], color=color, lw=3, label=source)
        for source, color in LIBRARY_COLORS.items()
    ]
    handles.append(Line2D([], [], marker="o", color="black", linestyle="none", markersize=4,
                          label="Activity >0.2× WT"))
    figure.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    figure.suptitle("EphB1 sequence relationships and activity-associated mutations", fontsize=14)
    return figure
