"""Entity-relationship diagram of the operational database, drawn from the ORM models.

Tables, columns and links come from `Base.metadata`, so the picture cannot drift
from the schema. Only the position of each table is chosen by hand (LAYOUT): a
new table must be placed there, otherwise rendering fails and says which one.

    poetry run python -m bnpl_credit_risk.data_platform.diagram   # or: make db-diagram
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.artist import Artist  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402
from sqlalchemy import Table  # noqa: E402

from bnpl_credit_risk.data_platform.models import Base  # noqa: E402
from bnpl_credit_risk.settings import project_root  # noqa: E402

DEFAULT_OUTPUT = project_root() / "docs" / "agent" / "images" / "schema_base_de_donnees.png"

# domain -> (label, fill colour, border colour)
DOMAINS = {
    "reference": ("Référentiels", "#eef2f7", "#7b8aa0"),
    "customer": ("Client (données personnelles synthétiques)", "#e3eefc", "#3a6fb5"),
    "application": ("Demande (connu au moment de la décision)", "#e4f4e6", "#3d8b4f"),
    "outcome": ("Après l'octroi : jamais lu par le scoring", "#fde8e4", "#c0472f"),
    "model": ("Sorties du modèle", "#efe7f8", "#7651a8"),
    "split": ("Découpage train / test et versions du modèle", "#fdf3dc", "#b7860b"),
    "campaign": ("Campagnes et actions", "#e2f3f3", "#2f8a8a"),
    "audit": ("Journal", "#f1f1f1", "#777777"),
}

# table -> (column, row, domain); columns run left to right, rows top to bottom.
LAYOUT = {
    "employment_type": (0, 0, "reference"),
    "customer_profile": (1, 0, "customer"),
    "customer": (2, 0, "customer"),
    "country": (3, 0, "reference"),
    "merchant": (4, 0, "reference"),
    "product_category": (5, 0, "reference"),
    "contact_history": (0, 1, "campaign"),
    "campaign_target": (1, 1, "campaign"),
    "application": (2, 1, "application"),
    "data_split_assignment": (3, 1, "split"),
    "data_split": (4, 1, "split"),
    "audit_log": (5, 1, "audit"),
    "campaign": (0, 2, "campaign"),
    "installment_schedule": (1, 2, "application"),
    "loan_outcome": (2, 2, "outcome"),
    "explanation": (3, 2, "model"),
    "prediction": (4, 2, "model"),
    "model_version": (5, 2, "split"),
    "monitoring_report": (5, 3, "model"),
}

BOX_WIDTH = 4.7
LINE_HEIGHT = 0.36
HEADER_HEIGHT = 0.55
COLUMN_GAP = 1.5
ROW_GAP = 1.4


def _column_lines(table: Table) -> list[str]:
    lines = []
    for column in table.columns:
        marker = "PK" if column.primary_key else ("FK" if column.foreign_keys else "")
        lines.append(f"{marker:<3}{column.name}  ·  {str(column.type).split('(')[0].lower()}")
    return lines


def _box_height(table: Table) -> float:
    return HEADER_HEIGHT + LINE_HEIGHT * (len(table.columns) + 0.4)


def _border_point(
    center: tuple[float, float], size: tuple[float, float], target: tuple[float, float]
) -> tuple[float, float]:
    """Where the line from the box centre towards `target` leaves the box."""
    (cx, cy), (w, h), (tx, ty) = center, size, target
    dx, dy = tx - cx, ty - cy
    scale = min(
        (w / 2) / abs(dx) if dx else float("inf"),
        (h / 2) / abs(dy) if dy else float("inf"),
    )
    return cx + dx * scale, cy + dy * scale


def render(output: Path = DEFAULT_OUTPUT) -> Path:
    tables = {table.name: table for table in Base.metadata.sorted_tables}
    missing = sorted(set(tables) - set(LAYOUT))
    if missing:
        raise ValueError(f"Place these tables in LAYOUT before rendering: {missing}")

    n_rows = max(row for _, row, _ in LAYOUT.values()) + 1
    row_heights = [
        max(_box_height(tables[name]) for name, (_, row, _) in LAYOUT.items() if row == r)
        for r in range(n_rows)
    ]
    row_top = [-sum(row_heights[:r]) - ROW_GAP * r for r in range(n_rows)]

    boxes: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
    for name, (col, row, _) in LAYOUT.items():
        height = _box_height(tables[name])
        x = col * (BOX_WIDTH + COLUMN_GAP)
        y_top = row_top[row] - (row_heights[row] - height) / 2
        boxes[name] = ((x + BOX_WIDTH / 2, y_top - height / 2), (BOX_WIDTH, height))

    n_cols = max(col for col, _, _ in LAYOUT.values()) + 1
    width = n_cols * BOX_WIDTH + (n_cols - 1) * COLUMN_GAP
    total_height = sum(row_heights) + ROW_GAP * (n_rows - 1)
    fig, ax = plt.subplots(figsize=(width * 0.95, (total_height + 3.2) * 0.95))
    ax.set_xlim(-0.5, width + 0.5)
    ax.set_ylim(-total_height - 2.2, 1.2)
    ax.axis("off")

    # Links first, so boxes are drawn over the line ends.
    for table in tables.values():
        for fk in table.foreign_keys:
            parent = fk.column.table.name
            one_to_one = fk.parent.primary_key and len(table.primary_key.columns) == 1
            (c1, s1), (c2, s2) = boxes[table.name], boxes[parent]
            start, end = _border_point(c1, s1, c2), _border_point(c2, s2, c1)
            ax.annotate(
                "",
                xy=end,
                xytext=start,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": "#444444",
                    "lw": 1.4,
                    "linestyle": "--" if one_to_one else "-",
                    "shrinkA": 2,
                    "shrinkB": 2,
                    "mutation_scale": 14,
                },
                zorder=1,
            )

    for name, ((cx, cy), (w, h)) in boxes.items():
        _, fill, border = DOMAINS[LAYOUT[name][2]]
        left, bottom = cx - w / 2, cy - h / 2
        ax.add_patch(
            FancyBboxPatch(
                (left, bottom),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                facecolor=fill,
                edgecolor=border,
                linewidth=2.2 if name == "loan_outcome" else 1.4,
                zorder=2,
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (left, bottom + h - HEADER_HEIGHT),
                w,
                HEADER_HEIGHT,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                facecolor=border,
                edgecolor=border,
                zorder=3,
            )
        )
        ax.text(
            cx,
            bottom + h - HEADER_HEIGHT / 2,
            name,
            ha="center",
            va="center",
            color="white",
            fontsize=12.5,
            fontweight="bold",
            zorder=4,
        )
        for i, line in enumerate(_column_lines(tables[name])):
            ax.text(
                left + 0.18,
                bottom + h - HEADER_HEIGHT - LINE_HEIGHT * (i + 0.8),
                line,
                ha="left",
                va="center",
                fontsize=9.6,
                family="monospace",
                color="#222222",
                zorder=4,
            )

    ax.text(
        0,
        0.75,
        f"Base opérationnelle « bnpl » — {len(tables)} tables, "
        f"{sum(len(t.foreign_keys) for t in tables.values())} liens",
        fontsize=19,
        fontweight="bold",
        ha="left",
        va="center",
    )
    ax.text(
        0,
        0.2,
        "Modèle relationnel normalisé (OLTP). Généré depuis "
        "src/bnpl_credit_risk/data_platform/models.py",
        fontsize=11.5,
        color="#555555",
        ha="left",
        va="center",
    )

    legend: list[Artist] = [
        Patch(facecolor=f, edgecolor=b, label=label) for label, f, b in DOMAINS.values()
    ]
    legend += [
        plt.Line2D([], [], color="#444444", lw=1.4, label="clé étrangère : plusieurs → un"),
        plt.Line2D(
            [],
            [],
            color="#444444",
            lw=1.4,
            linestyle="--",
            label="un → un (la clé étrangère est aussi la clé primaire)",
        ),
    ]
    ax.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=3,
        fontsize=11,
        frameon=False,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


if __name__ == "__main__":
    print(render())
