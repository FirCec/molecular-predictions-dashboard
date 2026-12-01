"""
Understanding Molecular Predictions - interactive dashboard (Task 1).

Where does the GNN predict aqueous solubility well, and where does it make larger
errors? Pages: Performance (overview -> patterns -> molecule), Molecule explorer,
Model settings, Dataset.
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
    "Minimum Degree": "min_degree",
}

# The three models compared everywhere: prediction column and a fixed colour.
# Colours are validated for colour-vision deficiencies and kept the same on every page.
MODELS = {
    "GNN": {"column": "logS_gnn", "color": "#00a888"},
    "ESOL formula": {"column": "logS_esol", "color": "#d28e05"},
    "Linear (5 descriptors)": {"column": "logS_linear", "color": "#e24d8b"},
}

# Molecular characteristics the user can relate the error to.
CHARACTERISTICS = {
    "Molecular weight (g/mol)": "mol_weight",
    "Heavy atoms": "heavy_atoms",
    "Aromatic proportion (aromatic atoms / heavy atoms)": "aromatic_proportion",
    "Halogen atoms (F, Cl, Br, I)": "halogens",
    "N and O atoms": "n_and_o_atoms",
    "H-bond donors": "h_bond_donors",
    "Rings": "n_rings",
    "Rotatable bonds": "n_rotatable_bonds",
    "Polar surface area (Å²)": "polar_surface_area",
    "logP (Crippen, fat vs water preference)": "logp",
}

SUBSETS = {
    "Unseen molecules (validation + test)": ["validation", "test"],
    "Test only (final, never used for choices)": ["test"],
    "Validation only (used to choose settings)": ["validation"],
    "Training molecules (seen by the GNN)": ["train"],
    "All molecules": ["train", "validation", "test"],
}

# Characteristics with few possible values: grouped as 0, 1, 2, 3+ instead of quartiles.
SMALL_COUNTS = {"halogens", "n_rings", "h_bond_donors"}

# Solubility bands (log S): same bands as the ESOL analysis of 19 Nov.
BANDS = [-np.inf, -6, -2, 0, np.inf]
BAND_LABELS = ["very insoluble (< -6)", "poorly soluble (-6 to -2)",
               "soluble (-2 to 0)", "very soluble (≥ 0)"]

# Diverging colour scale for the error: blue = predicted too low,
# grey = correct, red = predicted too high (more soluble than measured).
ERROR_COLORSCALE = [[0.0, "#184f95"], [0.5, "#cfcdc8"], [1.0, "#b8302f"]]
ERROR_LIMIT = 3
GRID = "#ecebe8"
CHART_WIDTH = 600
CHART_HEIGHT = 560


# --- Data loading -------------------------------------------------------------

@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    """Molecules with measured log S, the three models' predictions and errors."""
    df = pd.read_csv(path).rename(columns=COLUMN_NAMES)
    df["name"] = df["name"].str.strip()
    for model in MODELS.values():
        error_col = model["column"].replace("logS_", "error_")
        df[error_col] = df[model["column"]] - df["logS_measured"]
    df["band"] = pd.cut(df["logS_measured"], BANDS, labels=BAND_LABELS, right=False)
    return df


@st.cache_data
def load_runs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    runs = pd.read_csv(RESULTS_DIR / "runs.csv")
    curves = pd.read_csv(RESULTS_DIR / "curves.csv")
    final_curve = pd.read_csv(RESULTS_DIR / "final_curve.csv")
    best = json.loads((RESULTS_DIR / "best_setting.json").read_text())
    return runs, curves, final_curve, best


def error_col(model_name: str) -> str:
    return MODELS[model_name]["column"].replace("logS_", "error_")


def mae(errors: pd.Series) -> float:
    return float(errors.abs().mean())


def rmse(errors: pd.Series) -> float:
    return float(np.sqrt((errors ** 2).mean()))


# --- Global filters (sidebar, shared by every page) ---------------------------

def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Sidebar filters. They apply to every chart and table on every page."""
    st.sidebar.header("Filters")
    subset = st.sidebar.selectbox(
        "Molecules", list(SUBSETS), key="subset",
        help="Errors on training molecules are optimistic: the GNN has seen them. "
             "Unseen molecules give an honest picture; the test set is the final score.",
    )
    low, high = float(df["logS_measured"].min()), float(df["logS_measured"].max())
    band = st.sidebar.slider("Measured log S", low, high, (low, high), step=0.1, key="logs_range")
    structure = st.sidebar.selectbox(
        "Structure", ["All", "With an aromatic ring", "Without aromatic ring",
                      "With halogen atoms", "Without halogen atoms"], key="structure",
    )
    mask = df["split"].isin(SUBSETS[subset]) & df["logS_measured"].between(*band)
    if structure == "With an aromatic ring":
        mask &= df["aromatic_atoms"] > 0
    elif structure == "Without aromatic ring":
        mask &= df["aromatic_atoms"] == 0
    elif structure == "With halogen atoms":
        mask &= df["halogens"] > 0
    elif structure == "Without halogen atoms":
        mask &= df["halogens"] == 0
    selected = df[mask]
    st.sidebar.metric("Selected molecules", f"{len(selected):,} / {len(df):,}")
    st.sidebar.caption("log S is the log10 of solubility in mol/L: "
                       "1 unit = 10 times more (or less) soluble.")
    return selected


# --- Charts -------------------------------------------------------------------

def base_layout(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", y=0.97, yanchor="top"),
        height=height, plot_bgcolor="white", margin=dict(l=70, r=20, t=95, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="center", x=0.5),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True, title_standoff=12)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def make_parity_plot(df: pd.DataFrame, model_name: str, selected_index=None) -> go.Figure:
    """Measured vs predicted log S, one dot per molecule, coloured by signed error."""
    pred, err = MODELS[model_name]["column"], error_col(model_name)
    low = min(-12.0, df["logS_measured"].min(), df[pred].min()) - 0.5
    high = max(2.0, df["logS_measured"].max(), df[pred].max()) + 0.5
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[low, high], y=[low, high], mode="lines", hoverinfo="skip",
        line=dict(color="#8a8984", width=2, dash="dash"), name="Perfect prediction",
    ))
    fig.add_trace(go.Scatter(
        x=df["logS_measured"], y=df[pred], mode="markers", name="Molecule",
        marker=dict(size=9, color=df[err], colorscale=ERROR_COLORSCALE,
                    cmin=-ERROR_LIMIT, cmax=ERROR_LIMIT, line=dict(color="white", width=1),
                    colorbar=dict(title="Error<br>(pred − meas)")),
        customdata=np.column_stack([df.index, df["name"], df[err], df["split"]]),
        hovertemplate=("<b>%{customdata[1]}</b> (%{customdata[3]})<br>"
                       "Measured log S: %{x:.2f}<br>Predicted log S: %{y:.2f}<br>"
                       "Error: %{customdata[2]:+.2f}<extra></extra>"),
    ))
    if selected_index is not None and selected_index in df.index:
        row = df.loc[selected_index]
        fig.add_trace(go.Scatter(
            x=[row["logS_measured"]], y=[row[pred]], mode="markers", hoverinfo="skip",
            marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color="#1f1f1f", width=2.5)),
            name="Selected molecule",
        ))
    fig.update_layout(
        title=dict(text=f"{model_name}: predicted vs measured solubility", x=0.5, xanchor="center"),
        xaxis_title="Measured log S (mol/L)", yaxis_title="Predicted log S (mol/L)",
        width=CHART_WIDTH, height=CHART_HEIGHT, showlegend=False, plot_bgcolor="white",
        margin=dict(l=70, r=10, t=60, b=60),
    )
    fig.update_xaxes(range=[low, high], dtick=2, constrain="domain", gridcolor=GRID, zeroline=False)
    fig.update_yaxes(range=[low, high], dtick=2, scaleanchor="x", scaleratio=1,
                     constrain="domain", gridcolor=GRID, zeroline=False)
    return fig


def grouped_error_bars(table: pd.DataFrame, group_col: str, value: str, title: str,
                       y_title: str, x_title: str) -> go.Figure:
    """One bar per model and group. table has columns group_col, model, value, n."""
    fig = go.Figure()
    for model_name, spec in MODELS.items():
        part = table[table["model"] == model_name]
        fig.add_trace(go.Bar(
            x=part[group_col].astype(str).str.replace(" (", "<br>(", regex=False),
            y=part[value], name=model_name,
            marker=dict(color=spec["color"], line=dict(color="white", width=2)),
            customdata=part[["n"]],
            hovertemplate=(f"<b>{model_name}</b><br>%{{x}}<br>{y_title}: %{{y:.2f}}"
                           "<br>%{customdata[0]} molecules<extra></extra>"),
        ))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05,
                      xaxis_title=x_title, yaxis_title=y_title)
    if value == "signed":
        fig.add_hline(y=0, line=dict(color="#8a8984", width=1))
    return base_layout(fig, title)


def error_table(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """MAE, mean signed error and count per group and model."""
    rows = []
    for group, part in df.groupby(group_col, observed=True):
        for model_name in MODELS:
            e = part[error_col(model_name)]
            rows.append(dict(group=group, model=model_name, mae=mae(e),
                             signed=float(e.mean()), n=len(part)))
    return pd.DataFrame(rows)


def characteristic_groups(df: pd.DataFrame, column: str) -> pd.Series:
    """Group a characteristic into readable bins: small counts as 0,1,2,3+; others in quartiles."""
    values = df[column]
    if column in SMALL_COUNTS:
        capped = values.clip(upper=3).astype(int)
        labels = {0: "0", 1: "1", 2: "2", 3: "3+"}
        return pd.Categorical(capped.map(labels), categories=["0", "1", "2", "3+"], ordered=True)
    bins = pd.qcut(values, 4, duplicates="drop")
    labels = [f"{iv.left:.1f} – {iv.right:.1f}" for iv in bins.cat.categories]
    return bins.cat.rename_categories(labels)


# --- Molecule details ---------------------------------------------------------

@st.cache_data
def molecule_svg(smiles: str, width: int = 360, height: int = 260) -> str:
    mol = Chem.MolFromSmiles(smiles)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    drawer.drawOptions().clearBackground = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def molecule_card(row: pd.Series) -> None:
    """Details on demand for one molecule: structure, values, errors, characteristics."""
    st.markdown(f"### {row['name']}")
    st.image(molecule_svg(row["smiles"]))
    st.caption(f"SMILES `{row['smiles']}` · {row['split']} set")
    cols = st.columns(len(MODELS) + 1)
    cols[0].metric("Measured log S", f"{row['logS_measured']:.2f}")
    for col, (model_name, spec) in zip(cols[1:], MODELS.items()):
        e = row[error_col(model_name)]
        col.metric(model_name, f"{row[spec['column']]:.2f}", f"{e:+.2f} error",
                   delta_color="off")
    gnn_error = row["error_gnn"]
    factor = 10 ** abs(gnn_error)
    direction = "more" if gnn_error > 0 else "less"
    st.markdown(
        f"The GNN predicts this molecule **{factor:.1f}× {direction} soluble** than measured"
        if abs(gnn_error) >= 0.1 else "The GNN prediction is **within 0.1 log units** of the measurement."
    )
    facts = pd.DataFrame({
        "Characteristic": ["Molecular weight", "Heavy atoms", "Aromatic proportion", "Halogen atoms",
                           "N and O atoms", "H-bond donors", "Rings", "Rotatable bonds",
                           "Polar surface area", "logP (Crippen)"],
        "Value": [f"{row['mol_weight']:.1f}", f"{row['heavy_atoms']:.0f}", f"{row['aromatic_proportion']:.2f}",
                  f"{row['halogens']:.0f}", f"{row['n_and_o_atoms']:.0f}", f"{row['h_bond_donors']:.0f}",
                  f"{row['n_rings']:.0f}", f"{row['n_rotatable_bonds']:.0f}",
                  f"{row['polar_surface_area']:.1f}", f"{row['logp']:.2f}"],
    })
    st.dataframe(facts, hide_index=True, width="stretch")


def remember_selection(event) -> None:
    """Store the molecule clicked in a chart so every page shows it."""
    points = event.selection.get("points", []) if event else []
    for point in points:
        if point.get("customdata"):
            st.session_state["selected_molecule"] = int(point["customdata"][0])
            break


# --- Pages --------------------------------------------------------------------

def performance_page() -> None:
    df_all = load_data(DATA_PATH)
    df = apply_filters(df_all)
    st.title("Where does the model predict solubility well, and where does it fail?")
    st.markdown("Graph neural network (GNN) trained on the molecular graph, compared with the "
                "2004 ESOL formula and a linear model on 5 descriptors, **on the same molecules**.")
    if df.empty:
        st.warning("No molecule matches the filters.")
        return

    # 1. Overview: one number per model
    st.subheader("1 · Overall error on the selected molecules")
    cols = st.columns(len(MODELS))
    esol_mae = mae(df[error_col("ESOL formula")])
    for col, model_name in zip(cols, MODELS):
        e = df[error_col(model_name)]
        delta = None if model_name == "ESOL formula" else f"{mae(e) - esol_mae:+.2f} vs ESOL"
        col.metric(f"{model_name} · MAE", f"{mae(e):.2f}", delta, delta_color="inverse",
                   help="Mean absolute error in log S units. 0.5 = typically off by a factor 3.")
        col.caption(f"RMSE {rmse(e):.2f} · {len(df)} molecules")
    better = (df["error_gnn"].abs() < df["error_esol"].abs()).mean()
    st.info(f"On these {len(df)} molecules the GNN is closer to the measurement than the ESOL "
            f"formula for **{better:.0%}** of them.")

    # 2. Parity plot + details on demand
    st.subheader("2 · Predicted vs measured: click a molecule")
    model_name = st.radio("Model shown", list(MODELS), horizontal=True, key="parity_model")
    selected = st.session_state.get("selected_molecule")
    with st.container(horizontal=True, gap="medium"):
        event = st.plotly_chart(make_parity_plot(df, model_name, selected), width="content",
                                on_select="rerun", selection_mode="points", key="parity")
        remember_selection(event)
        with st.container(width=440):
            selected = st.session_state.get("selected_molecule")
            if selected is not None and selected in df_all.index:
                molecule_card(df_all.loc[selected])
            else:
                st.markdown("**Click a dot** to see the molecule's structure, its measured "
                            "and predicted solubility and its characteristics.\n\n"
                            "- On the dashed line = perfect prediction\n"
                            "- **Red** = predicted *more* soluble than measured\n"
                            "- **Blue** = predicted *less* soluble than measured")

    # 3. Errors across measured solubility
    st.subheader("3 · How does the error change with measured solubility?")
    table = error_table(df, "band").rename(columns={"group": "band"})
    c1, c2 = st.columns(2)
    c1.plotly_chart(grouped_error_bars(table, "band", "mae", "Size of the error per solubility band",
                                       "MAE (log S)", "Measured solubility band"), width="stretch")
    c2.plotly_chart(grouped_error_bars(table, "band", "signed", "Direction of the error per band",
                                       "Mean signed error (pred − meas)", "Measured solubility band"),
                    width="stretch")
    gnn_rows = table[table["model"] == "GNN"]
    if len(gnn_rows) > 1:
        worst = gnn_rows.sort_values("mae").iloc[-1]
        best_band = gnn_rows.sort_values("mae").iloc[0]
        direction = "too soluble" if worst["signed"] > 0 else "too insoluble"
        st.markdown(f"**Finding:** the GNN is least accurate for **{worst['band']}** molecules "
                    f"(MAE {worst['mae']:.2f}, n = {worst['n']}), which it predicts on average "
                    f"{direction} ({worst['signed']:+.2f}); it is most accurate for "
                    f"**{best_band['band']}** molecules (MAE {best_band['mae']:.2f}, n = {best_band['n']}). "
                    "On the right chart, bars above zero = predicted too soluble, "
                    "below zero = predicted too insoluble.")

    # 4. Errors across molecular characteristics
    st.subheader("4 · How does the error change with molecular characteristics?")
    label = st.selectbox("Characteristic", list(CHARACTERISTICS), key="characteristic")
    column = CHARACTERISTICS[label]
    grouped = df.assign(group=characteristic_groups(df, column))
    table = error_table(grouped, "group")
    c1, c2 = st.columns(2)
    c1.plotly_chart(grouped_error_bars(table, "group", "mae", f"Size of the error by {label.split(' (')[0].lower()}",
                                       "MAE (log S)", label), width="stretch")
    c2.plotly_chart(grouped_error_bars(table, "group", "signed", "Direction of the error",
                                       "Mean signed error (pred − meas)", label), width="stretch")
    gnn_rows = table[table["model"] == "GNN"].sort_values("mae")
    if len(gnn_rows) > 1:
        st.markdown(f"**Finding:** GNN error ranges from {gnn_rows.iloc[0]['mae']:.2f} "
                    f"(group {gnn_rows.iloc[0]['group']}, n = {gnn_rows.iloc[0]['n']}) to "
                    f"{gnn_rows.iloc[-1]['mae']:.2f} (group {gnn_rows.iloc[-1]['group']}, "
                    f"n = {gnn_rows.iloc[-1]['n']}). Small groups (low n) are less reliable.")

    # 5. The molecules behind the pattern
    st.subheader("5 · Largest and smallest GNN errors in the selection")
    show = ["name", "split", "logS_measured", "logS_gnn", "error_gnn", "logS_esol", "error_esol"]
    config = {
        "name": "Molecule", "split": "Set",
        "logS_measured": st.column_config.NumberColumn("Measured", format="%.2f"),
        "logS_gnn": st.column_config.NumberColumn("GNN", format="%.2f"),
        "error_gnn": st.column_config.NumberColumn("GNN error", format="%+.2f"),
        "logS_esol": st.column_config.NumberColumn("ESOL", format="%.2f"),
        "error_esol": st.column_config.NumberColumn("ESOL error", format="%+.2f"),
    }
    ranked = df.reindex(df["error_gnn"].abs().sort_values(ascending=False).index)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Largest errors** (select a row)")
        ev = st.dataframe(ranked.head(8)[show], hide_index=True, column_config=config,
                          on_select="rerun", selection_mode="single-row", key="worst_table")
        if ev.selection.rows:
            st.session_state["selected_molecule"] = int(ranked.head(8).index[ev.selection.rows[0]])
    with c2:
        st.markdown("**Most accurate** (select a row)")
        ev = st.dataframe(ranked.tail(8)[::-1][show], hide_index=True, column_config=config,
                          on_select="rerun", selection_mode="single-row", key="best_table")
        if ev.selection.rows:
            st.session_state["selected_molecule"] = int(ranked.tail(8)[::-1].index[ev.selection.rows[0]])
    st.caption("A selected row opens in the details panel next to the parity plot (section 2) "
               "and on the Molecule explorer page.")


def explorer_page() -> None:
    df_all = load_data(DATA_PATH)
    df = apply_filters(df_all)
    st.title("Molecule explorer")
    st.markdown("All selected molecules, sorted by the size of the GNN error. "
                "Select a row to see the molecule.")
    order = df["error_gnn"].abs().sort_values(ascending=False).index
    table = df.loc[order]
    cols = ["name", "split", "logS_measured", "logS_gnn", "error_gnn", "logS_esol", "error_esol",
            "logS_linear", "error_linear", "mol_weight", "heavy_atoms", "aromatic_proportion",
            "halogens", "logp"]
    c1, c2 = st.columns([3, 2])
    with c1:
        ev = st.dataframe(
            table[cols], hide_index=True, height=640, on_select="rerun",
            selection_mode="single-row", key="explorer_table",
            column_config={
                "name": "Molecule", "split": "Set",
                "logS_measured": st.column_config.NumberColumn("Measured", format="%.2f"),
                "logS_gnn": st.column_config.NumberColumn("GNN", format="%.2f"),
                "error_gnn": st.column_config.NumberColumn("GNN error", format="%+.2f"),
                "logS_esol": st.column_config.NumberColumn("ESOL", format="%.2f"),
                "error_esol": st.column_config.NumberColumn("ESOL error", format="%+.2f"),
                "logS_linear": st.column_config.NumberColumn("Linear", format="%.2f"),
                "error_linear": st.column_config.NumberColumn("Linear error", format="%+.2f"),
                "mol_weight": st.column_config.NumberColumn("Mol. weight", format="%.0f"),
                "heavy_atoms": "Heavy atoms",
                "aromatic_proportion": st.column_config.NumberColumn("Aromatic prop.", format="%.2f"),
                "halogens": "Halogens",
                "logp": st.column_config.NumberColumn("logP", format="%.2f"),
            },
        )
        if ev.selection.rows:
            st.session_state["selected_molecule"] = int(table.index[ev.selection.rows[0]])
    with c2:
        selected = st.session_state.get("selected_molecule")
        if selected is not None and selected in df_all.index:
            molecule_card(df_all.loc[selected])
        else:
            st.info("Select a row to see the molecule.")


def settings_page() -> None:
    df_all = load_data(DATA_PATH)
    apply_filters(df_all)
    runs, curves, final_curve, best = load_runs()
    st.title("Model and settings exploration")
    st.markdown(
        "Data split: **random 80 / 10 / 10** (902 training, 112 validation, 114 test molecules), "
        "repeated with **3 split seeds**. Every setting was trained on each split; settings were "
        "compared on the **mean validation MAE** and the best epoch was chosen on validation. "
        "The test set was only read at the end."
    )
    nice = {"conv": "Graph layer", "pooling": "Pooling", "hidden": "Hidden size",
            "layers": "Layers", "dropout": "Dropout", "lr": "Learning rate"}
    st.subheader("Selected setting")
    cols = st.columns(len(best))
    for col, (key, value) in zip(cols, best.items()):
        col.metric(nice[key], str(value).upper() if key == "conv" else str(value))
    is_best = np.logical_and.reduce([runs[k] == v for k, v in best.items()])
    chosen = runs[is_best]
    st.markdown(
        f"Over {len(chosen)} runs of this setting (3 split seeds × up to 3 model seeds): "
        f"**test MAE {chosen['test_mae'].mean():.2f} ± {chosen['test_mae'].std():.2f}**, "
        f"test RMSE {chosen['test_rmse'].mean():.2f} ± {chosen['test_rmse'].std():.2f}. "
        "The dashboard shows the run on split seed 0, model seed 0."
    )

    st.subheader("What changed the result?")
    c1, c2 = st.columns(2)
    stage_a = runs[runs["stage"] == "A"].copy()
    stage_a["setting"] = stage_a["conv"].str.upper() + " + " + stage_a["pooling"] + " pooling"
    c1.plotly_chart(dot_summary(stage_a, "setting", "Graph layer and pooling (3 split seeds each)"),
                    width="stretch")
    var = runs[runs["stage"].isin(["A", "B"])].copy()
    rows = []
    for key in ["hidden", "layers", "dropout", "lr"]:
        others = [k for k in best if k != key]
        same = np.logical_and.reduce([var[k] == best[k] for k in others])
        part = var[same].copy()
        part["setting"] = nice[key] + " = " + part[key].astype(str)
        rows.append(part)
    one_at_a_time = pd.concat(rows).drop_duplicates("run_id")
    c2.plotly_chart(dot_summary(one_at_a_time, "setting",
                                "One setting changed at a time (around the best)"), width="stretch")

    seeds = chosen.copy()
    c1, c2 = st.columns(2)
    fig = go.Figure()
    for model_seed, part in seeds.groupby("model_seed"):
        fig.add_trace(go.Scatter(
            x=part["split_seed"].astype(str), y=part["test_mae"], mode="markers",
            name=f"model seed {model_seed}", marker=dict(size=11, line=dict(color="white", width=2)),
            hovertemplate="split seed %{x}<br>test MAE %{y:.3f}<extra></extra>",
        ))
    fig.update_layout(xaxis_title="Split seed", yaxis_title="Test MAE (log S)")
    c1.plotly_chart(base_layout(fig, "Split seed vs model seed (selected setting)"), width="stretch")
    split_spread = seeds.groupby("model_seed")["test_mae"].std().mean()
    model_spread = seeds.groupby("split_seed")["test_mae"].std().mean()
    c1.caption(f"Spread caused by the split: ±{split_spread:.3f} · by the model seed: ±{model_spread:.3f} "
               "(mean standard deviation of the test MAE).")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=final_curve["epoch"], y=final_curve["train_mae"], name="Training MAE",
                             line=dict(color="#8a8984", width=2)))
    fig.add_trace(go.Scatter(x=final_curve["epoch"], y=final_curve["val_mae"], name="Validation MAE",
                             line=dict(color=MODELS["GNN"]["color"], width=2)))
    best_epoch = int(final_curve.loc[final_curve["val_mae"].idxmin(), "epoch"])
    fig.add_vline(x=best_epoch, line=dict(color="#1f1f1f", width=1, dash="dot"),
                  annotation_text=f"kept: epoch {best_epoch}")
    fig.update_layout(xaxis_title="Epoch", yaxis_title="MAE (log S)", hovermode="x unified")
    c2.plotly_chart(base_layout(fig, "Training curve of the shown model"), width="stretch")

    st.subheader("All runs")
    st.dataframe(runs.drop(columns=["seconds"]), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in runs.columns if c.endswith(("_mae", "_rmse"))})


def dot_summary(runs: pd.DataFrame, group: str, title: str) -> go.Figure:
    """Validation MAE: one dot per run, a bar for the mean of each setting."""
    order = runs.groupby(group)["val_mae"].mean().sort_values().index.tolist()
    fig = go.Figure()
    means = runs.groupby(group)["val_mae"].mean().reindex(order)
    fig.add_trace(go.Bar(x=means.values, y=order, orientation="h", name="Mean over split seeds",
                         marker=dict(color="#cfe9e3", line=dict(color="white", width=2)),
                         hovertemplate="%{y}<br>mean validation MAE %{x:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=runs["val_mae"], y=runs[group], mode="markers", name="One run",
                             marker=dict(size=9, color=MODELS["GNN"]["color"],
                                         line=dict(color="white", width=1.5)),
                             customdata=runs[["split_seed"]],
                             hovertemplate="%{y}<br>split seed %{customdata[0]}: "
                                           "validation MAE %{x:.3f}<extra></extra>"))
    fig.update_layout(xaxis_title="Validation MAE (log S), lower is better",
                      yaxis=dict(categoryorder="array", categoryarray=order[::-1]))
    fig.update_xaxes(range=[0, max(0.8, runs["val_mae"].max() + 0.05)])
    return base_layout(fig, title, height=380 + 12 * len(order))


def dataset_page() -> None:
    df_all = load_data(DATA_PATH)
    df = apply_filters(df_all)
    st.title("The ESOL dataset")
    st.markdown(f"{len(df):,} selected molecules, with predictions and RDKit characteristics. "
                "Click a column header to sort.")
    st.dataframe(df.drop(columns=["band"]), width="stretch", height=640, hide_index=True)


# --- App ----------------------------------------------------------------------

st.set_page_config(page_title="Understanding Molecular Predictions", layout="wide")
page = st.navigation([
    st.Page(performance_page, title="Performance", icon=":material/insights:", default=True),
    st.Page(explorer_page, title="Molecule explorer", icon=":material/science:", url_path="molecules"),
    st.Page(settings_page, title="Model settings", icon=":material/tune:", url_path="settings"),
    st.Page(dataset_page, title="Dataset", icon=":material/table_chart:", url_path="dataset"),
])
page.run()
