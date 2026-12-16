import csv
import re
from pathlib import Path

from .models import ProcessingResult, StructuredComplaintOutput


REPORT_COLUMNS = [
    "source_file",
    "processing_status",
    "customer_name",
    "email",
    "phone_number",
    "complaint_category",
    "issue_description",
    "resolution_provided",
    "complaint",
    "escalation_required",
    "supporting_document_available",
    "overall_case_status",
    "customer_email",
    "case_summary",
    "structured_data_path",
    "customer_email_path",
    "case_summary_path",
    "error",
]


def output_stem(filename):
    path = Path(filename)
    stem = path.stem
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    extension = re.sub(r"[^A-Za-z0-9._-]+", "_", path.suffix.lower().lstrip("."))
    return "{}_{}".format(safe or "document", extension) if extension else (safe or "document")


class OutputWriter:
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.structured_dir = self.output_dir / "structured_data"
        self.emails_dir = self.output_dir / "customer_emails"
        self.summaries_dir = self.output_dir / "case_summaries"
        for directory in (self.structured_dir, self.emails_dir, self.summaries_dir):
            directory.mkdir(parents=True, exist_ok=True)

    def write_success(self, result):
        stem = output_stem(result.source_file)
        structured_path = self.structured_dir / (stem + ".json")
        email_path = self.emails_dir / (stem + ".txt")
        summary_path = self.summaries_dir / (stem + ".txt")

        structured_output = StructuredComplaintOutput(
            case=result.case,
            customer_email=result.customer_email,
            case_summary=result.case_summary,
        )
        structured_path.write_text(
            structured_output.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        email_path.write_text(result.customer_email.render() + "\n", encoding="utf-8")
        summary_path.write_text(result.case_summary.render() + "\n", encoding="utf-8")
        return {
            "structured_data_path": str(structured_path),
            "customer_email_path": str(email_path),
            "case_summary_path": str(summary_path),
        }

    def load_completed(self, filenames):
        """Rebuild successful results from saved outputs so finished documents are skipped."""
        completed = {}
        for filename in filenames:
            stem = output_stem(filename)
            structured_path = self.structured_dir / (stem + ".json")
            email_path = self.emails_dir / (stem + ".txt")
            summary_path = self.summaries_dir / (stem + ".txt")
            if not (structured_path.is_file() and email_path.is_file() and summary_path.is_file()):
                continue
            try:
                structured_output = StructuredComplaintOutput.model_validate_json(
                    structured_path.read_text(encoding="utf-8")
                )
                email = email_path.read_text(encoding="utf-8").strip()
                summary = summary_path.read_text(encoding="utf-8").strip()
            except (OSError, ValueError):
                continue
            if (
                email == structured_output.customer_email.render()
                and summary == structured_output.case_summary.render()
            ):
                completed[filename] = ProcessingResult(
                    source_file=filename,
                    status="success",
                    case=structured_output.case,
                    customer_email=structured_output.customer_email,
                    case_summary=structured_output.case_summary,
                )
        return completed

    def write_report(self, results):
        report_path = self.output_dir / "final_report.csv"
        rows = []
        for result in results:
            row = {
                "source_file": result.source_file,
                "processing_status": result.status,
                "customer_email": result.customer_email.render() if result.customer_email else "",
                "case_summary": result.case_summary.render() if result.case_summary else "",
                "structured_data_path": "",
                "customer_email_path": "",
                "case_summary_path": "",
                "error": result.error or "",
            }
            if result.case is not None:
                row.update(result.case.model_dump(mode="json"))
            if result.status == "success":
                stem = output_stem(result.source_file)
                row.update(
                    {
                        "structured_data_path": str(self.structured_dir / (stem + ".json")),
                        "customer_email_path": str(self.emails_dir / (stem + ".txt")),
                        "case_summary_path": str(self.summaries_dir / (stem + ".txt")),
                    }
                )
            rows.append(row)

        with report_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=REPORT_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        return report_path
