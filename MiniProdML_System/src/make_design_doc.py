"""Builds the design doc PDF (Deliverable 2) from the actual results produced
by this repo's scripts (train.py's eval report, benchmark_latency's output,
drift_check's findings)."""
import json
import os
import textwrap

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, Preformatted,
    SimpleDocTemplate, Spacer, Table, TableStyle,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_REPORT = os.path.join(BASE_DIR, "artifacts", "eval", "eval_report.json")
OUT_PATH = os.path.join(BASE_DIR, "artifacts", "Design_Doc.pdf")
DIAGRAM = os.path.join(BASE_DIR, "demo", "architecture_diagram.png")

with open(EVAL_REPORT) as f:
    report = json.load(f)

# Palette: warm charcoal + oxblood, no blue anywhere.
HEADING_COLOR = colors.HexColor("#2B2420")
ACCENT_COLOR = colors.HexColor("#7A3B2E")
RULE_COLOR = colors.HexColor("#C9A66B")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="H1Custom", fontSize=17, leading=21, spaceAfter=10, spaceBefore=4,
                           textColor=HEADING_COLOR, fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="H2Custom", fontSize=13, leading=16, spaceAfter=6, spaceBefore=14,
                           textColor=ACCENT_COLOR, fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="BodyCustom", fontSize=10.2, leading=14.5, spaceAfter=8,
                           fontName="Helvetica", alignment=4))
styles.add(ParagraphStyle(name="Small", fontSize=8.8, leading=12, textColor=colors.HexColor("#6B6255")))

story = []


def h1(text):
    story.append(Paragraph(text, styles["H1Custom"]))


def h2(text):
    story.append(Paragraph(text, styles["H2Custom"]))


def body(text):
    story.append(Paragraph(text, styles["BodyCustom"]))


def bullets(items):
    story.append(ListFlowable(
        [ListItem(Paragraph(item, styles["BodyCustom"]), leftIndent=14) for item in items],
        bulletType="bullet", start="-",
    ))
    story.append(Spacer(1, 6))


# ---------------- Title ----------------
story.append(Paragraph("Mini Production ML System", styles["H1Custom"]))
story.append(Paragraph("Employee Attrition Risk Scoring &ndash; Design Document",
                        ParagraphStyle(name="Subtitle", fontSize=12.5, textColor=colors.HexColor("#5A5248"))))
story.append(Spacer(1, 14))

# ---------------- 1. Problem definition and metrics ----------------
h2("1. Problem Definition and Metrics")
body(
    "I'm predicting which employees are likely to leave, so an HR business partner can get ahead "
    "of a resignation instead of finding out about it in an exit interview. I'm reusing the IBM HR "
    "Analytics Employee Attrition dataset from an earlier course project of mine (Apex Project-2), "
    "but this time the assignment is to build it as something that could actually run, not just "
    "produce a notebook of results."
)
body("It's a binary classification problem: Attrition is Yes or No.")
body(
    "I picked ROC-AUC as my main metric rather than accuracy. The way I imagine this actually being "
    "used is as a ranked list HR can work through &ndash; who are this quarter's highest-risk people "
    "&ndash; and AUC measures how well the model ranks people across all thresholds, which fits that "
    "better than a single accuracy number tied to one cutoff. I still report accuracy, precision and "
    "recall alongside it, mainly so someone outside the ML side can sanity-check the model in plain "
    "terms, and because missing someone who's about to quit is worse than an unnecessary check-in "
    "with someone who wasn't going anywhere. Recall captures a bit of that asymmetry."
)

# ---------------- 2. Data and feature design ----------------
h2("2. Data and Feature Design")
body(
    "Source is the same Kaggle HR dataset as before, here treated as if it were a daily HRIS export "
    "landing in a folder. Target is Attrition. I dropped EmployeeCount, StandardHours and Over18 "
    "since they're constant across every row and carry nothing. The raw data itself I'm treating as "
    "clean ground truth; missing values only show up later, in the simulated incoming batch I use to "
    "test the drift check (Section 5)."
)
body("Six engineered features live in <font face='Courier'>src/features.py</font>:")
bullets([
    "SatisfactionIndex is just the mean of JobSatisfaction, EnvironmentSatisfaction, "
    "RelationshipSatisfaction and WorkLifeBalance, so I get one aggregate number instead of four "
    "separately noisy ones.",
    "TenureRatio is YearsAtCompany divided by TotalWorkingYears+1 &ndash; roughly, how much of "
    "someone's whole career has been spent here.",
    "IncomePerYearWorked is MonthlyIncome over TotalWorkingYears+1, because raw income mixes up pay "
    "with seniority and I wanted pay relative to career stage instead.",
    "PromotionGap is YearsSinceLastPromotion over YearsAtCompany+1, meant to catch a stalled career.",
    "JobHoppingRate is NumCompaniesWorked over TotalWorkingYears+1.",
    "OverTime_LowSatisfaction multiplies the OverTime flag by how low JobSatisfaction is, since "
    "overtime by itself didn't seem as telling as overtime combined with someone who's already "
    "unhappy.",
])
body(
    "All six are just ratios or averages over fields that already sit on one employee record, so "
    "there's nothing that needs a different code path for training versus serving &ndash; no lookup "
    "into another system, no separate \"online\" version of a feature. That matters more than it "
    "sounds: train.py and api.py both call the exact same "
    "<font face='Courier'>engineer_features()</font> / <font face='Courier'>build_model_matrix()</font> "
    "functions from features.py (see the diagram in Section 8), so I can't accidentally compute a "
    "feature slightly differently in the two places, which is the usual way training-serving skew "
    "creeps in. The serving side also reindexes onto the exact column list saved at training time "
    "(<font face='Courier'>encoder_columns.joblib</font>), so if a single incoming record is missing "
    "a category the training data had, it gets filled with zero instead of quietly shifting every "
    "column after it."
)
body(
    "For ingestion, <font face='Courier'>src/ingest.py</font> picks up new CSV files from "
    "<font face='Courier'>data/incoming/</font>, appends them onto "
    "<font face='Courier'>data/training_table.csv</font>, and writes a log of which file, how many "
    "rows, and when. It keeps track of what it's already ingested, so running it twice on the same "
    "folder doesn't double-count anything."
)

# ---------------- 3. Model choice and evaluation ----------------
h2("3. Model Choice and Evaluation")
body(
    "Baseline is Logistic Regression, same as I used in Apex Project-2 &ndash; simple, fast, and "
    "easy to explain if someone asks why the model flagged a particular employee. Candidate is "
    "XGBoost, since that's what came out on top for precision in that earlier project's model "
    "comparison."
)
body(
    "SMOTE only gets applied to the training fold, after the split. I got this wrong the first time "
    "around in Apex Project-2 &ndash; resampled before splitting, which let synthetic rows derived "
    "from the test set leak into training and made the numbers look better than they were. Not "
    "repeating that here."
)

table_data = [
    ["Model", "Accuracy", "Precision", "Recall", "ROC-AUC"],
    ["Logistic Regression (baseline)", f"{report['baseline']['accuracy']:.3f}",
     f"{report['baseline']['precision']:.3f}", f"{report['baseline']['recall']:.3f}",
     f"{report['baseline']['roc_auc']:.3f}"],
    ["XGBoost (candidate)", f"{report['candidate']['accuracy']:.3f}",
     f"{report['candidate']['precision']:.3f}", f"{report['candidate']['recall']:.3f}",
     f"{report['candidate']['roc_auc']:.3f}"],
]
tbl = Table(table_data, colWidths=[1.9 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch])
tbl.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), HEADING_COLOR),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("FONTSIZE", (0, 0), (-1, -1), 9.5),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B0A99C")),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F6F1E7")]),
    ("ALIGN", (1, 0), (-1, -1), "CENTER"),
    ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
]))
story.append(tbl)
story.append(Spacer(1, 10))

body(f"{report['promotion_reason']}")
body(
    f"I want to flag that this isn't a failed run. XGBoost's accuracy looks better on paper "
    f"({report['candidate']['accuracy']:.3f} against {report['baseline']['accuracy']:.3f}), but it "
    f"gets there by leaning on the majority class, and its recall on the \"Yes\" class &ndash; the "
    f"one I actually care about &ndash; drops accordingly. The promotion gate did what it was "
    f"supposed to and kept the model that ranks at-risk employees better instead of the one that "
    f"just looks better on a threshold-dependent number. If I only looked at accuracy I would have "
    f"shipped the worse model."
)
body(
    "Promotion rule: candidate ROC-AUC has to clear 0.75, and can't be more than 0.01 below the "
    "baseline's AUC. Both models get saved, along with the promoted one's metadata "
    "(<font face='Courier'>models/promoted_model_meta.json</font>) and the full evaluation report."
)

# ---------------- 4. Serving and inference pattern ----------------
h2("4. Serving and Inference Pattern")
body(
    "I went with a plain request-response API (FastAPI, POST /predict) rather than a batch job. The "
    "way I picture someone using this, an HR partner is looking up one person before a scheduled "
    "conversation, so there's an actual human waiting on the answer and it needs to feel instant, "
    "not \"check back after the nightly run.\" It's also a one-record lookup, not a sweep across the "
    "whole company, which is another point in favour of request-response over batch."
)
body(
    "The API loads whatever train.py's promotion gate picked, not just whatever finished training "
    "most recently, and it returns the model's name and version alongside the prediction so I can "
    "tell which model produced a given score after the fact."
)
body("I benchmarked it with 100 sequential requests against the running API:")
bullets([
    "average latency: 23.65 ms",
    "p95 latency: 39.84 ms",
    "throughput: about 42 requests/second, single worker, one client",
])
body(
    "That's well inside what feels instant for an interactive lookup. What I haven't tested is "
    "concurrent load &ndash; multiple HR users hitting it at once &ndash; which would need several "
    "Uvicorn workers behind a load balancer and a proper concurrent benchmark, not just a sequential "
    "one."
)

# ---------------- 5. Data pipeline and retraining strategy ----------------
h2("5. Data Pipeline and Retraining Strategy")
body(
    "New records show up as periodic batch files, and ingest.py appends them into the training "
    "table. To actually exercise the pipeline I made up a second batch "
    "(<font face='Courier'>batch_2026-08-08.csv</font>) with a deliberate problem baked in: a "
    "hypothetical new-graduate hiring wave (younger, roughly 45% lower income than the existing "
    "workforce) plus 15% of rows missing EnvironmentSatisfaction, standing in for a schema hiccup "
    "upstream."
)
body("The retraining trigger (<font face='Courier'>monitoring/retrain_trigger.py</font>) fires if any of these are true:")
bullets([
    "at least 150 new labeled rows have come in since the last training run",
    "ROC-AUC on recent labeled feedback has dropped 0.03 or more from the promoted model's AUC",
    "the drift check below has flagged something",
    "it's been 90 days since the last retrain regardless of anything else",
])
body(
    "It's written as a small, testable function rather than something wired into an actual "
    "scheduler &ndash; in a real deployment a daily job would call it with numbers pulled from "
    "whatever's tracking those metrics."
)

story.append(PageBreak())

# ---------------- 6. Monitoring plan ----------------
h2("6. Monitoring Plan and Basic Alerts")
body("If I were actually running this, here's roughly what I'd want watched, and by whom:")
bullets([
    "Infra metrics: average and p95 latency, error rate. On-call engineer's dashboard; page them if "
    "p95 goes over 500ms for a sustained period or error rate crosses 2% in a 5-minute window.",
    "Data and feature metrics: row counts, null rates, mean/std drift per feature. This is the ML "
    "engineer's dashboard; any WARNING out of drift_check.py after an ingest should raise a flag.",
    "Model and business metrics: AUC on recent labeled feedback, prediction volume by risk band. "
    "I'd send this as a weekly digest to whoever on the HR analytics side owns this, with an alert "
    "if AUC crosses the retrain threshold from Section 5.",
])
body(
    "What I actually built is the second one. drift_check.py compares the newest incoming batch "
    "against the training distribution &ndash; null counts, out-of-range values, and mean/std shift "
    "on five columns, two of which are engineered features rather than raw inputs, so drift in the "
    "derived signal gets caught too, not only in the raw data. Running it against the drifted batch "
    "I made up, it correctly caught five real issues:"
)
bullets([
    "12 null values in EnvironmentSatisfaction, 15% of the batch",
    "MonthlyIncome mean off by 44.6% from reference (my threshold is 20%)",
    "MonthlyIncome std off by 46.4% (threshold 30%)",
    "Age mean off by 28.5% (threshold 20%)",
    "Age std off by 31.9% (threshold 30%)",
])
body("The full terminal output is in the screenshots (Section 9).")

h2("7. Incident Scenario")
body(
    "Say the upstream HRIS export gets renamed without anyone telling me &ndash; "
    "EnvironmentSatisfaction becomes EnvSatisfactionScore, and the ingestion script no longer "
    "recognises the column, so it comes through as 100% null."
)
body(
    "drift_check.py catches this on the very next run, the same way it already caught a 15% "
    "null-injection in Section 6, and it does that well before there's enough new labeled data to "
    "notice the problem through a drop in model accuracy."
)
body("From there:")
bullets([
    "retrain_trigger.py's drift_flagged signal comes back true, which raises an alert rather than "
    "letting a retrain run silently on bad data",
    "whoever's on call checks the ingest log against the new file's actual columns and spots the "
    "rename",
    "ingestion gets paused, or that file gets quarantined, until the schema mapping is fixed",
    "the model that's currently serving stays as-is &ndash; there's nothing to roll back, since the "
    "bad batch never made it into a training run. It would only turn into a rollback if a retrain "
    "had already happened on the corrupted data before anyone noticed, which is exactly the case "
    "this check is meant to prevent",
])

# ---------------- 8. Architecture, demo evidence ----------------
diagram_block = [
    Paragraph("8. Architecture Diagram", styles["H2Custom"]),
    Image(DIAGRAM, width=6.8 * inch, height=6.8 * inch * (1422 / 2064)),
    Spacer(1, 8),
    Paragraph(
        "Left to right: HRIS export, batch ingestion, training table, the shared feature module, "
        "baseline/candidate training, the promotion gate, the model registry, the serving API, and "
        "the HR partner using it. Monitoring sits underneath &ndash; it reads each new batch on its "
        "own and feeds back into the retraining trigger, which loops back up into training.",
        styles["BodyCustom"],
    ),
]
story.append(KeepTogether(diagram_block))

story.append(PageBreak())
h2("9. Demo Screenshots")
body(
    "Real captured output from running this repo, not mockups: the training run, a live API call, "
    "the latency benchmark, the drift check catching the simulated bad batch, and the test suite."
)
DEMO_SCREENSHOTS = [
    ("demo/screenshot_1_training_run.png", "train.py &ndash; baseline vs candidate, promotion decision"),
    ("demo/screenshot_2_api_predict_call.png", "api.py &ndash; live /health and /predict calls"),
    ("demo/screenshot_3_latency_benchmark.png", "benchmark_latency.py &ndash; 100 requests against the running API"),
    ("demo/screenshot_4_drift_check.png", "drift_check.py &ndash; flagging the simulated drifted batch"),
    ("demo/screenshot_5_test_suite.png", "pytest &ndash; 11 tests passing"),
]
for img_path, caption in DEMO_SCREENSHOTS:
    full_path = os.path.join(BASE_DIR, img_path)
    with PILImage.open(full_path) as im:
        px_w, px_h = im.size
    display_w = 6.6 * inch
    display_h = display_w * (px_h / px_w)
    screenshot_block = [
        Image(full_path, width=display_w, height=display_h),
        Spacer(1, 3),
        Paragraph(caption, styles["Small"]),
        Spacer(1, 10),
    ]
    story.append(KeepTogether(screenshot_block))

story.append(PageBreak())
h2("10. Trade-offs, Limitations, and What I'd Do Next")
body(
    "The model registry here is just a folder plus a metadata JSON file, not something like MLflow. "
    "That's fine for tracking one promoted model at a time but wouldn't scale to running several "
    "model versions or an A/B test side by side."
)
body(
    "I chose synchronous, one-at-a-time scoring on purpose (Section 4) because that's how I imagine "
    "this actually gets used. If HR ever wanted a company-wide risk dashboard refreshed for "
    "everyone at once, that would push toward precomputing scores in batch and caching them instead."
)
body(
    "The retraining trigger and the monitoring checks are demonstrated with example inputs, not "
    "hooked up to a real scheduler or an alerting system, and there's no live feedback loop yet "
    "actually tracking which predictions turned out right. Latency was only measured with a single "
    "sequential client against one worker process, so I don't actually know how it holds up under "
    "concurrent load."
)
body(
    "Given more time, the things I'd do next: put the API in a container, add some form of auth to "
    "/predict, start logging real prediction outcomes so the \"recent labeled feedback AUC\" the "
    "retrain trigger currently just takes as an input becomes a real number instead of an assumption, "
    "and swap the JSON-file model registry for something more real once there's more than one model "
    "version to keep track of."
)

story.append(Spacer(1, 10))
story.append(Paragraph(
    "Employee Attrition Risk Scoring &ndash; Mini Production ML System design document.",
    styles["Small"],
))

# ---------------- Appendix A: Source Code ----------------
# No external code host is being used for this submission, so the full source
# is included here rather than as a separate zip/link.
styles.add(ParagraphStyle(name="CodeFile", fontSize=8.6, leading=11, fontName="Courier",
                           backColor=colors.HexColor("#F6F1E7")))

CODE_FILES = [
    ("src/config.py", "Centralized configuration"),
    ("src/features.py", "Shared feature engineering module (train + serve)"),
    ("src/ingest.py", "Batch data ingestion"),
    ("src/train.py", "Training pipeline + promotion gate"),
    ("src/api.py", "FastAPI serving endpoint"),
    ("src/benchmark_latency.py", "Latency/throughput benchmark"),
    ("monitoring/drift_check.py", "Data quality / drift check"),
    ("monitoring/retrain_trigger.py", "Retraining trigger logic"),
    ("tests/test_features.py", "Tests - feature engineering"),
    ("tests/test_api.py", "Tests - serving API"),
    ("tests/test_retrain_trigger.py", "Tests - retrain trigger"),
]
MAX_LINE_WIDTH = 108

story.append(PageBreak())
story.append(Paragraph("Appendix A: Source Code", styles["H1Custom"]))
story.append(Paragraph(
    "Full source of every script referenced above, included inline since this submission does not "
    "use an external code host.",
    styles["BodyCustom"],
))
story.append(Spacer(1, 8))

for rel_path, description in CODE_FILES:
    file_path = os.path.join(BASE_DIR, rel_path)
    with open(file_path, encoding="utf-8") as f:
        raw_lines = f.read().splitlines()

    wrapped_lines = []
    for line in raw_lines:
        if len(line) <= MAX_LINE_WIDTH:
            wrapped_lines.append(line)
        else:
            wrapped_lines.extend(textwrap.wrap(
                line, width=MAX_LINE_WIDTH, subsequent_indent="    ",
                break_long_words=False, break_on_hyphens=False,
            ) or [""])

    story.append(PageBreak())
    story.append(Paragraph(f"<font face='Courier' size='11'>{rel_path}</font> &ndash; {description}",
                            styles["H2Custom"]))
    story.append(Preformatted("\n".join(wrapped_lines), styles["CodeFile"]))

doc = SimpleDocTemplate(OUT_PATH, pagesize=LETTER,
                         topMargin=0.7 * inch, bottomMargin=0.7 * inch,
                         leftMargin=0.75 * inch, rightMargin=0.75 * inch)
doc.build(story)
print(f"Saved {OUT_PATH}")
