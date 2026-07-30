"""
Generates a small set of synthetic sample documents so the RAG pipeline can be
run and tested end-to-end without requiring real company files.

Produces (into --out-dir, default ./sample_data):
    Contracts.pdf         - 3-page English contract (penalty clause, warranty, Project Alpha)
    Contract_Arabic.docx  - Arabic contract (بند غرامة تأخير, مشروع Alpha)
    Budget.xlsx           - two sheets: Budgets and Actuals (one project over budget)
    MeetingNotes.docx     - English meeting notes mentioning Project Alpha and Huawei
    Invoice.jpg           - scanned-style invoice image (OCR test target)
    Employees.csv         - simple employee roster
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _contracts_pdf(out_dir: Path) -> Path:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "SERVICE AGREEMENT - PROJECT ALPHA", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        7,
        "This Service Agreement (the 'Agreement') is entered into between Acme Holdings "
        "and Huawei Technologies Co., Ltd. for the delivery of network infrastructure "
        "services under Project Alpha. The vendor shall deliver all milestones according "
        "to the schedule defined in Appendix A.",
    )

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 10, "Section 6 - Penalties and Warranty", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        7,
        "6.1 Delay Penalty Clause: If the vendor fails to meet an agreed milestone date, "
        "a penalty of 10% of the milestone value shall be deducted for each week of delay, "
        "up to a maximum of 30% of total contract value.\n\n"
        "6.2 Warranty: The vendor provides a 24-month warranty on all delivered hardware "
        "starting from the acceptance date. Warranty claims must be reported within 30 days "
        "of the defect being discovered.",
    )

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 10, "Section 9 - Termination", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        7,
        "Either party may terminate this Agreement for convenience with 60 days written "
        "notice. In case of termination, all outstanding invoices related to Project Alpha "
        "become immediately due.",
    )

    path = out_dir / "Contracts.pdf"
    pdf.output(str(path))
    return path


def _contract_arabic_docx(out_dir: Path) -> Path:
    import docx

    doc = docx.Document()
    doc.add_heading("عقد خدمات - مشروع Alpha", level=1)
    doc.add_paragraph(
        "تم إبرام هذا العقد بين شركة Acme القابضة وشركة Huawei للتقنيات، بخصوص تنفيذ "
        "أعمال البنية التحتية للشبكات الخاصة بمشروع Alpha."
    )
    doc.add_heading("البند 6: الغرامات والضمان", level=2)
    doc.add_paragraph(
        "6.1 بند غرامة التأخير: في حال تأخر المورد عن تسليم أي مرحلة من مراحل المشروع في "
        "تاريخها المحدد، يتم خصم غرامة تأخير بنسبة 10% من قيمة المرحلة عن كل أسبوع تأخير، "
        "بحد أقصى 30% من إجمالي قيمة العقد."
    )
    doc.add_paragraph(
        "6.2 الضمان: يقدم المورد ضمانًا لمدة 24 شهرًا على جميع الأجهزة المسلمة، تبدأ من "
        "تاريخ الاستلام النهائي."
    )
    path = out_dir / "Contract_Arabic.docx"
    doc.save(str(path))
    return path


def _budget_xlsx(out_dir: Path) -> Path:
    budgets = pd.DataFrame(
        {
            "Project": ["Project Alpha", "Project Beta", "Project Gamma"],
            "Department": ["Networking", "Marketing", "R&D"],
            "Budget (USD)": [500000, 120000, 300000],
        }
    )
    actuals = pd.DataFrame(
        {
            "Project": ["Project Alpha", "Project Beta", "Project Gamma"],
            "Actual Spend (USD)": [560000, 95000, 300500],
            "Status": ["Over Budget", "Under Budget", "Over Budget"],
        }
    )
    path = out_dir / "Budget.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        budgets.to_excel(writer, sheet_name="Budgets", index=False)
        actuals.to_excel(writer, sheet_name="Actuals", index=False)
    return path


def _meeting_notes_docx(out_dir: Path) -> Path:
    import docx

    doc = docx.Document()
    doc.add_heading("Meeting Notes - Weekly Sync", level=1)
    doc.add_paragraph("Date: 2026-07-20")
    doc.add_paragraph("Attendees: Sara, Omar, Lina, John (Huawei liaison)")
    doc.add_heading("Discussion", level=2)
    doc.add_paragraph(
        "Project Alpha network rollout is currently 2 weeks behind schedule due to a delayed "
        "shipment of switches from Huawei. The penalty clause in the contract may be invoked "
        "if the delay exceeds 3 weeks."
    )
    doc.add_paragraph(
        "Budget review flagged that Project Alpha has already exceeded its allocated budget "
        "by roughly 12%. Finance requested a revised forecast by next Friday."
    )
    doc.add_heading("Action Items", level=2)
    doc.add_paragraph("1. Omar to follow up with Huawei on the shipment ETA.")
    doc.add_paragraph("2. Lina to prepare an updated budget forecast for Project Alpha.")
    doc.add_paragraph("3. Sara to review the warranty terms for the delivered hardware batch.")
    path = out_dir / "MeetingNotes.docx"
    doc.save(str(path))
    return path


def _invoice_jpg(out_dir: Path) -> Path:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (900, 500), color="white")
    draw = ImageDraw.Draw(img)

    try:
        font_title = ImageFont.truetype("arial.ttf", 28)
        font_body = ImageFont.truetype("arial.ttf", 20)
    except Exception:
        font_title = ImageFont.load_default()
        font_body = ImageFont.load_default()

    lines = [
        ("INVOICE #INV-2026-0143", font_title),
        ("", font_body),
        ("Vendor: Huawei Technologies Co., Ltd.", font_body),
        ("Project: Project Alpha - Network Equipment", font_body),
        ("Date: 2026-07-15", font_body),
        ("", font_body),
        ("Description: Core switches and routers (batch 3)", font_body),
        ("Amount Due: USD 48,500.00", font_body),
        ("Payment Terms: Net 30 days", font_body),
        ("Warranty: 24 months from delivery date", font_body),
    ]

    y = 30
    for text, font in lines:
        draw.text((40, y), text, fill="black", font=font)
        y += 40

    path = out_dir / "Invoice.jpg"
    img.save(path, quality=95)
    return path


def _employees_csv(out_dir: Path) -> Path:
    df = pd.DataFrame(
        {
            "Employee ID": [101, 102, 103, 104, 105],
            "Name": ["Sara Ahmed", "Omar Khaled", "Lina Youssef", "John Carter", "Mona Saeed"],
            "Department": ["Networking", "Networking", "Finance", "Vendor Relations", "R&D"],
            "Role": ["Project Manager", "Network Engineer", "Financial Analyst", "Account Manager", "Researcher"],
            "Project": ["Project Alpha", "Project Alpha", "Project Alpha", "Project Alpha", "Project Gamma"],
        }
    )
    path = out_dir / "Employees.csv"
    df.to_csv(path, index=False)
    return path


def generate_all(out_dir: str = "./sample_data") -> list:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    generators = [
        _contracts_pdf,
        _contract_arabic_docx,
        _budget_xlsx,
        _meeting_notes_docx,
        _invoice_jpg,
        _employees_csv,
    ]
    created = []
    for gen in generators:
        created.append(gen(out_path))
    return created


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic sample documents for EKIP.")
    parser.add_argument("--out-dir", default="./sample_data")
    args = parser.parse_args()

    files = generate_all(args.out_dir)
    print("Generated sample files:")
    for f in files:
        print(f" - {f}")
