"""Generates the architecture diagram (Deliverable 3) as a PNG."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BOX_STYLE = dict(boxstyle="round,pad=0.35", linewidth=1.5)
COLORS = {
    "source": "#EDE6D6", "pipeline": "#D9E1C4", "model": "#F0D28A",
    "serving": "#E3AE93", "monitor": "#D9C8B4",
}
EDGE_COLOR = "#332B25"
BOX_W, BOX_H = 2.9, 0.95


def box(ax, xy, text, color, w=BOX_W, h=BOX_H):
    x, y = xy
    rect = FancyBboxPatch((x, y), w, h, facecolor=color, edgecolor="#333333", **BOX_STYLE)
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.8)
    return (x, y, w, h)


def straight_arrow(ax, start, end, label="", dashed=False, color="#444444"):
    style = "dashed" if dashed else "solid"
    patch = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                             color=color, linewidth=1.2, linestyle=style,
                             connectionstyle="arc3,rad=0.0")
    ax.add_patch(patch)
    if label:
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        ax.text(mx, my + 0.12, label, fontsize=7.3, color="#555555", style="italic", ha="center")


def down(b):
    x, y, w, h = b
    return (x + w / 2, y)


def up(b):
    x, y, w, h = b
    return (x + w / 2, y + h)


def left(b):
    x, y, w, h = b
    return (x, y + h / 2)


def right(b):
    x, y, w, h = b
    return (x + w, y + h / 2)


fig, ax = plt.subplots(figsize=(13, 9))
ax.set_xlim(0, 13)
ax.set_ylim(0, 10.3)
ax.axis("off")
ax.set_title("Mini Production ML System - Employee Attrition Risk Scoring", fontsize=14, weight="bold", pad=14)

# Column A: data pipeline (x = 0.4 - 3.3)
A_X = 0.4
b_source = box(ax, (A_X, 8.6), "HRIS data export\n(daily CSV drop)", COLORS["source"])
b_incoming = box(ax, (A_X, 7.1), "data/incoming/\n(new batch files)", COLORS["source"])
b_ingest = box(ax, (A_X, 5.6), "ingest.py\n(batch ingestion,\nlogs rows/date)", COLORS["pipeline"])
b_table = box(ax, (A_X, 4.1), "training_table.csv\n(training data table)", COLORS["pipeline"])

# Column B: training + monitoring (x = 5.05 - 7.95)
B_X = 5.05
b_features = box(ax, (B_X, 4.1), "features.py\n(SHARED module -\ntrain & serve both call this)", COLORS["pipeline"])
b_train = box(ax, (B_X, 5.6), "train.py\nbaseline (LogReg) vs\ncandidate (XGBoost)", COLORS["model"])
b_eval = box(ax, (B_X, 7.1), "artifacts/eval/\neval_report.json", COLORS["model"])

b_drift = box(ax, (B_X, 2.15), "monitoring/drift_check.py\n(nulls, mean/std shift\nvs reference)", COLORS["monitor"])
b_retrain = box(ax, (B_X, 0.5), "monitoring/retrain_trigger.py\n(3-signal decision)", COLORS["monitor"])

# Column C: serving (x = 9.7 - 12.6)
C_X = 9.7
b_promo = box(ax, (C_X, 5.6), "Promotion gate\n(AUC threshold rule)", COLORS["model"])
b_registry = box(ax, (C_X, 4.1), "models/\npromoted_model.joblib\n+ version metadata", COLORS["model"])
b_api = box(ax, (C_X, 2.6), "api.py\nFastAPI /predict\n(online, request-response)", COLORS["serving"])
b_hr = box(ax, (C_X, 1.1), "HR business partner\n(1:1 lookup before\nretention conversation)", COLORS["source"])

# --- Column A internal flow (top to bottom) ---
straight_arrow(ax, down(b_source), up(b_incoming))
straight_arrow(ax, down(b_incoming), up(b_ingest))
straight_arrow(ax, down(b_ingest), up(b_table))

# --- A -> B ---
straight_arrow(ax, right(b_table), left(b_features), "reads")
straight_arrow(ax, right(b_incoming), (B_X, 2.15 + 0.95 / 2), "new batch\nvs reference")

# --- Column B internal flow ---
straight_arrow(ax, up(b_features), down(b_train), "engineered\nfeatures")
straight_arrow(ax, up(b_train), down(b_eval), "metrics")
straight_arrow(ax, down(b_drift), up(b_retrain), "drift flag")

# --- B -> C ---
straight_arrow(ax, right(b_train), left(b_promo))
straight_arrow(ax, down(b_promo), up(b_registry))
straight_arrow(ax, down(b_registry), up(b_api), "loads promoted\nmodel")
straight_arrow(ax, down(b_api), up(b_hr), "prediction +\nprobability")

# --- Feedback loop: retrain_trigger -> train.py, routed through the empty
# corridor between column B and column C (dashed, no other lines pass through it) ---
fx, fy, fw, fh = b_retrain
tx, ty, tw, th = b_train
corridor_x = (fx + fw) + 0.75
entry_y = ty + th - 0.2  # enter train.py near its top-right, clear of the promotion-gate arrow
straight_arrow(ax, right(b_retrain), (corridor_x, fy + fh / 2), dashed=True)
straight_arrow(ax, (corridor_x, fy + fh / 2), (corridor_x, entry_y), dashed=True)
ax.text(corridor_x + 0.15, (fy + fh / 2 + entry_y) / 2, "triggers\nretrain", fontsize=7.3,
        color="#555555", style="italic", ha="left", rotation=90)
straight_arrow(ax, (corridor_x, entry_y), (tx + tw, entry_y), dashed=True)

legend_items = [
    ("Data pipeline", COLORS["pipeline"]), ("Model training", COLORS["model"]),
    ("Serving", COLORS["serving"]), ("Monitoring", COLORS["monitor"]), ("External/source", COLORS["source"]),
]
for i, (label, color) in enumerate(legend_items):
    lx = 0.4 + i * 2.5
    ax.add_patch(FancyBboxPatch((lx, 9.9), 0.35, 0.25, facecolor=color, edgecolor="#333333", boxstyle="round,pad=0.05"))
    ax.text(lx + 0.5, 10.02, label, fontsize=8, va="center")

plt.tight_layout()
plt.savefig("demo/architecture_diagram.png", dpi=160, bbox_inches="tight")
print("Saved demo/architecture_diagram.png")
