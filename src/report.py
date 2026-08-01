"""
==========================================================
AURA Report Generator
==========================================================

Generates professional AI reports for chest X-rays.

Author: Parvathy Sabeesh
==========================================================
"""

from datetime import datetime

from src import config


LINE = "─" * 60


def calculate_risk(probabilities):
    """
    Determines overall patient risk.
    """

    highest = max(probabilities)

    if highest >= 0.85:
        return "HIGH"

    elif highest >= 0.60:
        return "MEDIUM"

    return "LOW"


def risk_icon(risk):

    icons = {
        "HIGH": "🔴",
        "MEDIUM": "🟠",
        "LOW": "🟢",
    }

    return icons[risk]


def recommendation(risk):
    """
    Generates clinical recommendation.
    """

    if risk == "HIGH":

        return (
            "Immediate review by a radiologist is recommended.\n"
            "Urgent clinical correlation is advised."
        )

    elif risk == "MEDIUM":

        return (
            "Further clinical evaluation and radiologist\n"
            "review are recommended."
        )

    return (
        "No urgent abnormalities detected.\n"
        "Continue routine clinical assessment."
    )


def generate_report(probabilities):
    """
    Generates a professional AI report.
    """

    findings = []

    for disease, probability in zip(
        config.CLASS_NAMES,
        probabilities,
    ):

        if probability >= config.PREDICTION_THRESHOLD:

            findings.append(
                (
                    disease,
                    probability,
                )
            )

    findings.sort(
        key=lambda x: x[1],
        reverse=True,
    )

    risk = calculate_risk(probabilities)

    report = []

    report.append("=" * 60)
    report.append("🩺  AURA AI RADIOLOGY REPORT")
    report.append("=" * 60)

    report.append(
        f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    report.append(f"Model     : {config.MODEL_NAME}")

    report.append("")

    report.append(LINE)

    report.append("PATIENT SCAN SUMMARY")

    report.append(LINE)

    report.append(
        f"Overall Risk : {risk_icon(risk)} {risk}"
    )

    report.append("")

    report.append(LINE)

    report.append("DETECTED FINDINGS")

    report.append(LINE)

    if findings:

        for disease, probability in findings:

            report.append(
                f"• {disease:<24} {probability:>6.1%}"
            )

    else:

        report.append("✓ No significant abnormalities detected.")

    report.append("")

    report.append(LINE)

    report.append("AI RECOMMENDATION")

    report.append(LINE)

    report.append(
        recommendation(risk)
    )

    report.append("")

    report.append(LINE)

    report.append("DISCLAIMER")

    report.append(LINE)

    report.append(
        "This report was generated automatically by AURA AI.\n"
        "It is intended for research and educational purposes\n"
        "only and must not replace clinical judgement."
    )

    report.append("")

    report.append("=" * 60)

    return "\n".join(report)


if __name__ == "__main__":

    sample = [
        0.12,
        0.93,
        0.25,
        0.74,
        0.09,
        0.16,
        0.88,
        0.07,
        0.10,
        0.64,
        0.11,
        0.18,
        0.05,
        0.01,
    ]

    print(generate_report(sample))