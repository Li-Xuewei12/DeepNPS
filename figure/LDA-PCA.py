"""Reproduce the LDA–PCA analysis for Fig. S10d–e.

From the repository root, with the supplied Extended Data 3 workbook, run
    python figure/LDA-PCA.py "path/to/Extended Data 3.xlsx" --output-dir fig-s10

Validated with Python 3.8, pandas 2.0.3, openpyxl 3.1.5, NumPy 1.24.4,
SciPy 1.10.1, scikit-learn 1.3.2, Matplotlib 3.7.3 and RDKit 2023.03.2.
The script exports the refitted coordinates and weights as CSV and renders
the two panels with the original six callout compounds.
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler


SHEET = "LDA-PCA Reproduction Data"
TARGET = "Neurotoxicity"
CALLOUT_IDS = (283, 13, 259, 43, 267, 147)


def fit_projection(workbook):
    data = pd.read_excel(workbook, sheet_name=SHEET, engine="openpyxl")
    features = data.columns.drop(["Input_Row", "smiles", TARGET])
    ordered = data.sort_values("Input_Row")
    if ordered["Input_Row"].tolist() != list(range(1, len(ordered) + 1)):
        raise ValueError("Input_Row must identify the original consecutive row order.")

    complete = ordered.dropna(subset=[TARGET, *features])
    low = complete.loc[complete[TARGET] <= 0.5]
    high = complete.loc[complete[TARGET] > 0.5]
    balanced = pd.concat([low, high.sample(n=len(low), random_state=42)], ignore_index=True)
    standardized = StandardScaler().fit_transform(balanced[features])

    lda = LinearDiscriminantAnalysis(n_components=1, solver="svd")
    lda_scores = lda.fit_transform(standardized, balanced[TARGET] > 0.5)
    residual = standardized - lda_scores @ lda.scalings_.T
    pca = PCA(n_components=1, svd_solver="full")
    pc1 = pca.fit_transform(residual).ravel()

    # Fig. S10e puts high-score points on the left. S10d shows the fitted LDA coefficients.
    points = pd.DataFrame(
        {
            "Point_ID": np.arange(1, len(balanced) + 1),
            "Input_Row": balanced["Input_Row"],
            "SMILES": balanced["smiles"],
            TARGET: balanced[TARGET],
            "LDA_x": -lda_scores.ravel(),
            "PCA_y": pc1,
        }
    )
    weights = pd.DataFrame(
        {
            "Feature": features,
            "LDA_Weight": lda.coef_[0],
            "PCA_Residual_Weight": pca.components_[0],
        }
    )
    print(f"{len(complete)} complete of {len(data)} input rows, {len(features)} descriptors")
    print(f"{len(low)} low-score and {len(high)} high-score rows before sampling")
    print(
        f"{len(points)} balanced points, residual PC1 variance {pca.explained_variance_ratio_[0]:.2%}"
    )
    return points, weights


def plot_projection(points, weights, output_dir):
    fig = plt.figure(figsize=(10.8, 10.0), layout="constrained")
    layout = fig.add_gridspec(2, 2, height_ratios=(1, 2.1), width_ratios=(4, 1.1))
    bars = fig.add_subplot(layout[0, 0])
    top = weights.loc[weights["LDA_Weight"].abs().nlargest(10).index]
    negative = top.loc[top["LDA_Weight"] < 0].sort_values("LDA_Weight", ascending=False)
    positive = top.loc[top["LDA_Weight"] >= 0].sort_values("LDA_Weight")
    top = pd.concat([negative, positive])
    coefficients = top["LDA_Weight"]
    bars.barh(top["Feature"], coefficients, color=np.where(coefficients > 0, "#DF2E2C", "#184593"))
    bars.invert_yaxis()
    bars.axvline(0, color="0.3", linewidth=0.7)
    bars.set_xlabel("Fitted LDA coefficient")
    bars.set_title("d", loc="left", fontweight="bold")

    scatter = fig.add_subplot(layout[1, 0])
    artist = scatter.scatter(
        points["LDA_x"],
        points["PCA_y"],
        c=points[TARGET],
        cmap="RdYlBu_r",
        vmin=0,
        vmax=1,
        alpha=0.7,
        s=26,
        edgecolors="white",
        linewidths=0.4,
        zorder=2,
    )
    fig.colorbar(artist, ax=scatter, label="Predicted Neurotoxicity score", pad=0.03)
    scatter.axvline(0, color="0.65", linestyle="--", linewidth=0.9)
    scatter.set(xlabel="Supervised dimension (LDA)", ylabel="Residual PC1")
    scatter.set_title("e", loc="left", fontweight="bold")

    structures = layout[1, 1].subgridspec(len(CALLOUT_IDS), 1)
    callouts = points.set_index("Point_ID").loc[list(CALLOUT_IDS)]
    for row, (point_id, point) in enumerate(callouts.iterrows()):
        xy = (point.LDA_x, point.PCA_y)
        scatter.scatter(*xy, facecolors="none", edgecolors="black", linewidths=0.65, s=45, zorder=3)
        panel = fig.add_subplot(structures[row, 0])
        molecule = Chem.MolFromSmiles(point.SMILES)
        if molecule is None:
            raise ValueError(f"Invalid callout SMILES for point {point_id}")
        panel.imshow(Draw.MolToImage(molecule, size=(280, 140)))
        panel.set_axis_off()
        panel.set_title(f"Point {point_id}  ·  {point[TARGET]:.3f}", fontsize=8)
        connector = ConnectionPatch(
            xyA=xy,
            coordsA=scatter.transData,
            xyB=(0, 0.5),
            coordsB=panel.transAxes,
            linestyle=(0, (4, 4)),
            color="0.45",
            linewidth=0.5,
            zorder=1,
            clip_on=False,
        )
        connector.set_in_layout(False)
        fig.add_artist(connector)

    fig.savefig(output_dir / "Fig.S10d-e.png", dpi=300)
    fig.savefig(output_dir / "Fig.S10d-e.pdf")
    plt.close(fig)


def main():
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="Path to Extended Data 3.xlsx")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("fig-s10"),
        help="Directory for the figure and numeric exports",
    )
    args = parser.parse_args()

    points, weights = fit_projection(args.workbook)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    points.to_csv(args.output_dir / "Fig.S10_points.csv", index=False)
    weights.to_csv(args.output_dir / "Fig.S10_weights.csv", index=False)
    plot_projection(points, weights, args.output_dir)


if __name__ == "__main__":
    main()
