"""
Understanding Molecular Predictions - interactive dashboard (Task 1).

Question: where does the GNN predict aqueous solubility well, and where does it make
larger errors? Two pages:
- Performance: overall error, predicted vs measured, error across measured solubility,
  error across molecular characteristics, and individual molecules.
- Model settings: data split, model, training settings and what the settings exploration found.
The data comes from run_experiments.py and make_dashboard_data.py (no training here).
Run with:  streamlit run app.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

# --- Settings -----------------------------------------------------------------

PROJECT_DIR = Path(__file__).parent
DATA_PATH = PROJECT_DIR / "data" / "processed" / "molecules.csv"
RESULTS_DIR = PROJECT_DIR / "results"

COLUMN_NAMES = {
    "Compound ID": "name",
    "smiles": "smiles",
    "measured log solubility in mols per litre": "logS_measured",
    "ESOL predicted log solubility in mols per litre": "logS_esol",
    "Molecular Weight": "mol_weight",
    "Number of H-Bond Donors": "h_bond_donors",
    "Number of Rings": "n_rings",
    "Number of Rotatable Bonds": "n_rotatable_bonds",
    "Polar Surface Area": "polar_surface_area",
}

# The GNN and the ESOL formula (the baseline from the CSV), each with a fixed colour.
MODELS = {
    "GNN": {"column": "logS_gnn", "error": "error_gnn", "color": "#00a888"},
    "ESOL formula": {"column": "logS_esol", "error": "error_esol", "color": "#d28e05"},
}

# Molecular characteristics = the descriptors of the ESOL dataset.
CHARACTERISTICS = {
    "Molecular weight (g/mol)": "mol_weight",
    "Number of rings": "n_rings",
    "H-bond donors": "h_bond_donors",
    "Rotatable bonds": "n_rotatable_bonds",
    "Polar surface area (Å²)": "polar_surface_area",
}
SMALL_COUNTS = {"n_rings", "h_bond_donors"}  # grouped as 0, 1, 2, 3+ (others: quartiles)

SUBSETS = {
    "Unseen molecules (validation + test)": ["validation", "test"],
    "Test only": ["test"],
    "Validation only": ["validation"],
    "Training molecules (seen by the GNN)": ["train"],
    "All molecules": ["train", "validation", "test"],
}

# Measured-solubility bands (log S), the same as in our first analysis of the ESOL formula.
BANDS = [-np.inf, -6, -2, 0, np.inf]
BAND_LABELS = ["very insoluble (< -6)", "poorly soluble (-6 to -2)",
               "soluble (-2 to 0)", "very soluble (≥ 0)"]

# Signed error colours: blue = predicted too insoluble, grey = correct, red = too soluble.
ERROR_COLORSCALE = [[0.0, "#184f95"], [0.5, "#cfcdc8"], [1.0, "#b8302f"]]
ERROR_LIMIT = 3
GRID = "#ecebe8"


# --- Data ---------------------------------------------------------------------

@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    """One row per molecule: measured log S, GNN and ESOL predictions, errors, split."""
    df = pd.read_csv(path).rename(columns=COLUMN_NAMES)
    df["name"] = df["name"].str.strip()
    for spec in MODELS.values():
        df[spec["error"]] = df[spec["column"]] - df["logS_measured"]  # predicted - measured
    df["band"] = pd.cut(df["logS_measured"], BANDS, labels=BAND_LABELS, right=False)
    return df


@st.cache_data
def load_runs():
    runs = pd.read_csv(RESULTS_DIR / "runs.csv")
    final_curve = pd.read_csv(RESULTS_DIR / "final_curve.csv")
    best = json.loads((RESULTS_DIR / "best_setting.json").read_text())
    return runs, final_curve, best


def mae(errors: pd.Series) -> float:
    return float(errors.abs().mean())


def rmse(errors: pd.Series) -> float:
    return float(np.sqrt((errors ** 2).mean()))


def select_molecules(df: pd.DataFrame) -> pd.DataFrame:
    """The one filter of the dashboard: which molecules are analysed."""
    subset = st.sidebar.selectbox(
        "Molecules", list(SUBSETS), key="subset",
        help="The GNN learned from the training molecules, so their errors are optimistic. "
             "Unseen molecules give an honest picture; the test set gives the final score.",
    )
    selected = df[df["split"].isin(SUBSETS[subset])]
    st.sidebar.metric("Molecules analysed", f"{len(selected):,} / {len(df):,}")
    st.sidebar.caption("log S = log10 of the solubility in mol/L: "
                       "1 unit = 10 times more (or less) soluble.")
    return selected


# --- Charts -------------------------------------------------------------------

def style(fig: go.Figure, title: str, x_title: str, y_title: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", y=0.97, yanchor="top"),
        xaxis_title=x_title, yaxis_title=y_title, height=height, plot_bgcolor="white",
        margin=dict(l=70, r=20, t=95, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="center", x=0.5),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True, title_standoff=12)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def parity_plot(df: pd.DataFrame, selected_index=None) -> go.Figure:
    """GNN predicted vs measured log S, one dot per molecule, coloured by signed error."""
    low = min(df["logS_measured"].min(), df["logS_gnn"].min()) - 0.5
    high = max(df["logS_measured"].max(), df["logS_gnn"].max()) + 0.5
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines", hoverinfo="skip",
                             line=dict(color="#8a8984", width=2, dash="dash")))
    fig.add_trace(go.Scatter(
        x=df["logS_measured"], y=df["logS_gnn"], mode="markers",
        marker=dict(size=9, color=df["error_gnn"], colorscale=ERROR_COLORSCALE,
                    cmin=-ERROR_LIMIT, cmax=ERROR_LIMIT, line=dict(color="white", width=1),
                    colorbar=dict(title="Error<br>(pred − meas)")),
        customdata=np.column_stack([df.index, df["name"], df["error_gnn"]]),
        hovertemplate=("<b>%{customdata[1]}</b><br>Measured log S: %{x:.2f}<br>"
                       "GNN prediction: %{y:.2f}<br>Error: %{customdata[2]:+.2f}<extra></extra>"),
    ))
    if selected_index is not None and selected_index in df.index:
        row = df.loc[selected_index]
        fig.add_trace(go.Scatter(x=[row["logS_measured"]], y=[row["logS_gnn"]], mode="markers",
                                 hoverinfo="skip",
                                 marker=dict(size=18, color="rgba(0,0,0,0)",
                                             line=dict(color="#1f1f1f", width=2.5))))
    fig = style(fig, "GNN: predicted vs measured solubility",
                "Measured log S (mol/L)", "Predicted log S (mol/L)", height=560)
    fig.update_layout(width=600, showlegend=False, margin=dict(l=70, r=10, t=60, b=60))
    fig.update_xaxes(range=[low, high], dtick=2, constrain="domain")
    fig.update_yaxes(range=[low, high], dtick=2, scaleanchor="x", scaleratio=1, constrain="domain")
    return fig


def error_by_group(df: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """MAE, mean signed error and number of molecules per group, for each model."""
    rows = []
    for group, part in df.groupby(groups, observed=True):
        for model, spec in MODELS.items():
            e = part[spec["error"]]
            rows.append(dict(group=str(group), model=model, mae=mae(e), signed=float(e.mean()),
                             n=len(part)))
    return pd.DataFrame(rows)


def grouped_bars(table: pd.DataFrame, value: str, title: str, x_title: str, y_title: str) -> go.Figure:
    """One bar per model and group."""
    fig = go.Figure()
    for model, spec in MODELS.items():
        part = table[table["model"] == model]
        fig.add_trace(go.Bar(
            x=part["group"].str.replace(" (", "<br>(", regex=False), y=part[value], name=model,
            marker=dict(color=spec["color"], line=dict(color="white", width=2)),
            customdata=part[["n"]],
            hovertemplate=f"<b>{model}</b><br>%{{x}}<br>{y_title}: %{{y:+.2f}}"
                          "<br>%{customdata[0]} molecules<extra></extra>",
        ))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05, xaxis_type="category")
    if value == "signed":
        fig.add_hline(y=0, line=dict(color="#8a8984", width=1))
    return style(fig, title, x_title, y_title)


def characteristic_groups(df: pd.DataFrame, column: str) -> pd.Series:
    """Small counts as 0, 1, 2, 3+; continuous values in quartiles labelled by their range."""
    values = df[column]
    if column in SMALL_COUNTS:
        capped = values.clip(upper=3).astype(int).map({0: "0", 1: "1", 2: "2", 3: "3+"})
        return pd.Categorical(capped, categories=["0", "1", "2", "3+"], ordered=True)
    bins = pd.qcut(values, 4, duplicates="drop")
    labels = []
    for c in bins.cat.categories:
        low, high = values[bins == c].min(), values[bins == c].max()
        labels.append(f"{low:.0f}" if round(low) == round(high) else f"{low:.0f} – {high:.0f}")
    return bins.cat.rename_categories(labels)


# --- One molecule -------------------------------------------------------------

@st.cache_data
def molecule_svg(smiles: str) -> str:
    drawer = rdMolDraw2D.MolDraw2DSVG(380, 280)
    drawer.drawOptions().clearBackground = False
    drawer.DrawMolecule(Chem.MolFromSmiles(smiles))
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def molecule_panel(row: pd.Series) -> None:
    """Structure, measured vs predicted solubility, errors and descriptors of one molecule."""
    st.image(molecule_svg(row["smiles"]))
    st.caption(f"`{row['smiles']}` · {row['split']} set")
    c1, c2, c3 = st.columns(3)
    c1.metric("Measured log S", f"{row['logS_measured']:.2f}")
    c2.metric("GNN", f"{row['logS_gnn']:.2f}", f"{row['error_gnn']:+.2f} error", delta_color="off")
    c3.metric("ESOL formula", f"{row['logS_esol']:.2f}", f"{row['error_esol']:+.2f} error",
              delta_color="off")
    e = row["error_gnn"]
    if abs(e) < 0.1:
        st.markdown("The GNN prediction is **within 0.1 log units** of the measurement.")
    else:
        factor = f"{10 ** abs(e):.0f}" if abs(e) >= 1 else f"{10 ** abs(e):.1f}"
        word = "more" if e > 0 else "less"
        st.markdown(f"The GNN predicts this molecule **{factor}× {word} soluble** than measured.")
    st.dataframe(pd.DataFrame({
        "Descriptor (ESOL dataset)": list(CHARACTERISTICS),
        "Value": [f"{row[c]:.0f}" if c in SMALL_COUNTS or c == "n_rotatable_bonds" else f"{row[c]:.1f}"
                  for c in CHARACTERISTICS.values()],
    }), hide_index=True, width="stretch")


# --- Page 1: Performance ------------------------------------------------------

def performance_page() -> None:
    df = select_molecules(load_data(DATA_PATH))
    st.title("Where does the GNN predict solubility well, and where does it fail?")
    st.markdown("A graph neural network (GNN) predicts the measured solubility (log S) of each "
                "molecule from its structure. It is compared with the 2004 **ESOL formula** "
                "on the same molecules.")

    # Overall error
    st.subheader("Overall error")
    g, e = df["error_gnn"], df["error_esol"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("GNN · MAE", f"{mae(g):.2f}", f"{mae(g) - mae(e):+.2f} vs ESOL", delta_color="inverse")
    c2.metric("GNN · RMSE", f"{rmse(g):.2f}", f"{rmse(g) - rmse(e):+.2f} vs ESOL", delta_color="inverse")
    c3.metric("ESOL formula · MAE", f"{mae(e):.2f}")
    c4.metric("ESOL formula · RMSE", f"{rmse(e):.2f}")
    st.caption(f"Errors in log S units, on {len(df):,} molecules. The GNN is closer to the "
               f"measurement than the formula for {(g.abs() < e.abs()).mean():.0%} of them.")

    # Predicted vs measured, next to the selected molecule
    st.subheader("Predicted vs measured, and individual molecules")
    order = df["error_gnn"].abs().sort_values(ascending=False).index.tolist()
    left, right = st.columns([5, 4], gap="large")
    with left:
        event = st.plotly_chart(parity_plot(df, st.session_state.get("molecule")), width="content",
                                on_select="rerun", selection_mode="points", key="parity")
        st.caption("Dashed line = perfect prediction. Red, above the line = predicted more soluble "
                   "than measured; blue, below = less soluble. Click a dot to open the molecule.")
        for point in (event.selection.get("points", []) if event else []):
            if point.get("customdata"):
                st.session_state["molecule"] = int(point["customdata"][0])
                break
    with right:
        if st.session_state.get("molecule") not in order:
            st.session_state["molecule"] = order[0]
        st.selectbox("Choose a molecule (sorted from the largest to the smallest GNN error)", order,
                     key="molecule",
                     format_func=lambda i: f"{df.at[i, 'name']}  (error {df.at[i, 'error_gnn']:+.2f})")
        molecule_panel(df.loc[st.session_state["molecule"]])

    # Error across measured solubility
    st.subheader("Error across measured solubility")
    table = error_by_group(df, df["band"])
    st.plotly_chart(grouped_bars(table, "signed", "Direction of the error per solubility band",
                                 "Measured solubility band", "Mean signed error (pred − meas)"),
                    width="stretch")
    gnn = table[table["model"] == "GNN"].sort_values("mae")
    if len(gnn) > 1:
        worst, best = gnn.iloc[-1], gnn.iloc[0]
        st.markdown(f"Above zero: predicted too soluble; below zero: too insoluble. The GNN is most "
                    f"accurate for **{best['group']}** molecules (MAE {best['mae']:.2f}, "
                    f"n = {best['n']}) and least accurate for **{worst['group']}** molecules "
                    f"(MAE {worst['mae']:.2f}, n = {worst['n']}).")

    # Error across molecular characteristics
    st.subheader("Error across molecular characteristics")
    label = st.selectbox("Characteristic", list(CHARACTERISTICS), key="characteristic")
    table = error_by_group(df, characteristic_groups(df, CHARACTERISTICS[label]))
    st.plotly_chart(grouped_bars(table, "mae", f"Size of the error by {label.split(' (')[0].lower()}",
                                 label, "MAE (log S)"), width="stretch")
    gnn = table[table["model"] == "GNN"].sort_values("mae")
    if len(gnn) > 1:
        st.markdown(f"GNN error from {gnn.iloc[0]['mae']:.2f} (group {gnn.iloc[0]['group']}, "
                    f"n = {gnn.iloc[0]['n']}) to {gnn.iloc[-1]['mae']:.2f} (group "
                    f"{gnn.iloc[-1]['group']}, n = {gnn.iloc[-1]['n']}). Groups with few molecules "
                    "are less reliable.")


# --- Page 2: Model settings ---------------------------------------------------

def setting_label(row: pd.Series, base: dict) -> str:
    label = f"{row['conv'].upper()} · {row['pooling']} pooling"
    changes = [f"{name} {row[key]:g}" for key, name in
               [("hidden", "hidden"), ("layers", "layers"), ("dropout", "dropout"), ("lr", "lr")]
               if row[key] != base[key]]
    return label + (" · " + ", ".join(changes) if changes else "")


def settings_page() -> None:
    #select_molecules(load_data(DATA_PATH))
    runs, final_curve, best = load_runs()
    st.title("Model and settings")

    chosen = runs[np.logical_and.reduce([runs[k] == v for k, v in best.items()])]
    first = runs[runs["model_seed"] == 0]
    pooling = first[first["stage"] == "A"].groupby("pooling")["val_mae"].mean()
    split_spread = chosen.groupby("model_seed")["test_mae"].std().mean()
    seed_spread = chosen.groupby("split_seed")["test_mae"].std().mean()
    st.info(f"**Finding:** sum pooling was the only change that clearly mattered "
            f"(validation MAE {pooling['sum']:.2f} vs {pooling['mean']:.2f} with mean pooling); "
            f"the other settings stayed within the variation between splits. "
            f"The split moved the test MAE more (±{split_spread:.2f}) than the model seed "
            f"(±{seed_spread:.2f}).")

    st.dataframe(pd.DataFrame({
        "": ["Data split", "Model", "Training", "Selection", "Test result"],
        "Setting": [
            "Random 80 / 10 / 10 (902 / 112 / 114 molecules), 3 split seeds",
            f"Molecule graph → {best['layers']} {best['conv'].upper()} layers (size {best['hidden']}) "
            f"→ {best['pooling']} pooling → log S",
            f"Adam, learning rate {best['lr']:g}, dropout {best['dropout']:g}, up to 300 epochs, "
            "best epoch on validation",
            "Lowest mean validation MAE over the 3 splits",
            f"MAE {chosen['test_mae'].mean():.2f} ± {chosen['test_mae'].std():.2f}, "
            f"RMSE {chosen['test_rmse'].mean():.2f} ± {chosen['test_rmse'].std():.2f} ({len(chosen)} runs)",
        ],
    }), hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    base = {"hidden": 64, "layers": 3, "dropout": 0.1, "lr": 0.001}
    settings = first.assign(setting=first.apply(setting_label, axis=1, base=base))
    summary = settings.groupby("setting")["val_mae"].agg(["mean", "std"]).sort_values("mean")
    chosen_label = setting_label(pd.Series(best), base)
    fig = go.Figure(go.Bar(
        x=summary["mean"], y=summary.index, orientation="h",
        marker=dict(color=[MODELS["GNN"]["color"] if s == chosen_label else "#c9c7c1"
                           for s in summary.index], line=dict(color="white", width=1)),
        customdata=summary[["std"]],
        hovertemplate="%{y}<br>mean validation MAE %{x:.3f} ± %{customdata[0]:.3f}<extra></extra>",
    ))
    fig.update_yaxes(categoryorder="array", categoryarray=summary.index[::-1].tolist())
    fig.update_xaxes(range=[0, summary["mean"].max() + 0.05])
    c1.plotly_chart(style(fig, "Settings tried (mean over 3 splits, green = selected)",
                          "Validation MAE (log S), lower is better", "", height=520),
                    width="stretch")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=final_curve["epoch"], y=final_curve["train_mae"], name="Training",
                             line=dict(color="#8a8984", width=2)))
    fig.add_trace(go.Scatter(x=final_curve["epoch"], y=final_curve["val_mae"], name="Validation",
                             line=dict(color=MODELS["GNN"]["color"], width=2)))
    best_epoch = int(final_curve.loc[final_curve["val_mae"].idxmin(), "epoch"])
    fig.add_vline(x=best_epoch, line=dict(color="#1f1f1f", width=1, dash="dot"),
                  annotation_text=f"kept: epoch {best_epoch}")
    fig.update_layout(hovermode="x unified")
    c2.plotly_chart(style(fig, "Training curve of the dashboard model (split seed 0)",
                          "Epoch", "MAE (log S)", height=520), width="stretch")

    with st.expander(f"All {len(runs)} runs"):
        st.dataframe(runs.drop(columns=["seconds"]), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f")
                                    for c in runs.columns if c.endswith(("_mae", "_rmse"))})


# --- App ----------------------------------------------------------------------

st.set_page_config(page_title="Understanding Molecular Predictions", layout="wide")
page = st.navigation([
    st.Page(performance_page, title="Performance", icon=":material/insights:", default=True),
    st.Page(settings_page, title="Model settings", icon=":material/tune:", url_path="settings"),
])
page.run()