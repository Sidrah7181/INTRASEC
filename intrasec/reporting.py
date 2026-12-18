"""Chart exports and compact PDF evaluation reports."""
from pathlib import Path
from datetime import datetime, timezone
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PALETTE = {"bg":"#0B0F19", "panel":"#151D2B", "text":"#F1F5F9", "muted":"#94A3B8", "red":"#DC2626", "green":"#22C55E", "blue":"#38BDF8"}


def export_evaluation_charts(class_bundle, reg_bundle, output_dir):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.facecolor":PALETTE["bg"], "axes.facecolor":PALETTE["panel"],
                         "axes.labelcolor":PALETTE["text"], "text.color":PALETTE["text"],
                         "xtick.color":PALETTE["muted"], "ytick.color":PALETTE["muted"]})
    if class_bundle:
        metrics = class_bundle.get("all_metrics", {class_bundle["name"]:class_bundle.get("metrics",{})})
        names = list(metrics); vals = [metrics[n].get("f1_macro", metrics[n]["f1_weighted"]) for n in names]
        fig, ax = plt.subplots(figsize=(7,4)); ax.bar(names, vals, color=PALETTE["red"])
        ax.set_ylim(0,1); ax.set_ylabel("Macro F1"); ax.set_title("Network classifier comparison")
        fig.tight_layout(); fig.savefig(out/"classifier_comparison.png", dpi=150); plt.close(fig)
    if reg_bundle and reg_bundle.get("evaluation"):
        actual = reg_bundle["evaluation"]["actual"]; predicted = reg_bundle["evaluation"]["predicted"]
        fig, ax = plt.subplots(figsize=(6,6)); ax.scatter(actual, predicted, s=8, alpha=.35, color=PALETTE["blue"])
        ax.set_xlabel("Actual Flow Duration"); ax.set_ylabel("Predicted Flow Duration"); ax.set_title("Actual vs predicted")
        fig.tight_layout(); fig.savefig(out/"duration_actual_vs_predicted.png", dpi=150); plt.close(fig)
        residual = [a-p for a,p in zip(actual,predicted)]
        fig, ax = plt.subplots(figsize=(7,4)); ax.hist(residual, bins=40, color=PALETTE["red"])
        ax.set_xlabel("Residual"); ax.set_ylabel("Count"); ax.set_title("Flow Duration residuals")
        fig.tight_layout(); fig.savefig(out/"duration_residuals.png", dpi=150); plt.close(fig)
    return sorted(out.glob("*.png"))


def create_pdf_report(class_bundle, reg_bundle, output_path, dataset_summary=None):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
    path = Path(output_path); path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(path), pagesize=letter)
    styles = getSampleStyleSheet(); story = [Paragraph("INTRASEC | Sprint 1 Evaluation", styles["Title"]),
        Paragraph(datetime.now(timezone.utc).strftime("Generated %Y-%m-%d %H:%M UTC"), styles["Normal"]), Spacer(1,14)]
    if dataset_summary:
        story.append(Paragraph("Dataset overview", styles["Heading2"]))
        rows = [[str(k), str(v)] for k,v in dataset_summary.items()]
        table = Table([["Metric","Value"]]+rows, colWidths=[220,260]); table.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1C2738")),("TEXTCOLOR",(0,0),(-1,0),colors.white),
            ("GRID",(0,0),(-1,-1),.4,colors.HexColor("#CBD5E1")),("PADDING",(0,0),(-1,-1),6)])); story += [table,Spacer(1,12)]
    if class_bundle:
        story.append(Paragraph("Network classification", styles["Heading2"]))
        metrics = class_bundle.get("metrics",{})
        story.append(Paragraph(f"Selected model: {class_bundle.get('name','unknown')} | " + " | ".join(
            f"{k}: {v:.4f}" for k,v in metrics.items() if isinstance(v,(int,float))), styles["BodyText"]))
    if reg_bundle:
        story.append(Paragraph("Flow Duration regression", styles["Heading2"]))
        story.append(Paragraph(f"Selected model: {reg_bundle.get('name','unknown')} | " + " | ".join(
            f"{k}: {v:.4f}" for k,v in reg_bundle.get("metrics",{}).items()), styles["BodyText"]))
    story += [Spacer(1,10), Paragraph(
        "Evaluation note: metrics are from a random holdout within this compact sample, not an independent dataset. CICIDS2017 labels are highly imbalanced; weighted scores are driven mainly by common classes. Review macro scores and per-class support/recall, especially for rare attacks, before using these models operationally.",
        styles["Italic"])]
    chart = path.parent.parent / "visualizations" / "classifier_comparison.png"
    if chart.exists():
        story += [PageBreak(), Paragraph("Model comparison", styles["Heading1"]), Spacer(1,14),
                  Image(str(chart), width=500, height=286)]
    doc.build(story)
    return path
