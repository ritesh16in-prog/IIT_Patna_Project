from contextlib import nullcontext
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from complaint_processor.document_loader import discover_documents, extract_text
from complaint_processor.models import (
    CaseSummary,
    ComplaintCase,
    CustomerEmail,
    ProcessingResult,
    StructuredComplaintOutput,
)
from complaint_processor.outputs import OutputWriter
from complaint_processor.transformers_client import TransformersClient
from complaint_processor.workflow import ComplaintWorkflow


CASE_DATA = {
    "customer_name": "Maya Patel",
    "email": "maya@example.com",
    "phone_number": None,
    "complaint_category": "Connectivity",
    "issue_description": "Internet connection drops repeatedly.",
    "resolution_provided": "None stated",
    "complaint": True,
    "escalation_required": True,
    "supporting_document_available": True,
    "overall_case_status": "Open",
}

EMAIL_DATA = {
    "greeting": "Dear Maya Patel,",
    "acknowledgment": "We understand that your internet connection drops repeatedly.",
    "resolution_or_review": "Your case is being reviewed.",
    "sign_off": "Regards",
}

SUMMARY_DATA = {
    "case_overview": "Customer reports recurring internet disconnections.",
    "key_issue": "Internet connection drops repeatedly.",
    "action_taken": "None stated",
    "current_status": "Open",
    "recommended_next_action": "Review the connection issue and determine an appropriate resolution.",
}


class FakeLLM:
    def __init__(self):
        self.calls = []

    def generate_json(self, prompt, schema):
        self.calls.append(("json", prompt, schema))
        fields = schema["properties"]
        if "customer_name" in fields:
            return CASE_DATA
        if "greeting" in fields:
            return EMAIL_DATA
        return SUMMARY_DATA


class WorkflowTests(unittest.TestCase):
    def test_extracts_validated_case_and_runs_separate_generation_tasks(self):
        client = FakeLLM()
        workflow = ComplaintWorkflow(client)

        case, email, summary = workflow.process("The internet connection keeps dropping.")

        self.assertIsInstance(case, ComplaintCase)
        self.assertTrue(case.complaint)
        self.assertIsInstance(email, CustomerEmail)
        self.assertIsInstance(summary, CaseSummary)
        self.assertIn("Dear Maya", email.render())
        self.assertIn("Case overview", summary.render())
        self.assertEqual([call[0] for call in client.calls].count("json"), 3)
        self.assertEqual([call[0] for call in client.calls].count("text"), 0)
        self.assertCountEqual(
            [tuple(call[2]["properties"]) for call in client.calls],
            [
                tuple(ComplaintCase.model_json_schema()["properties"]),
                tuple(CustomerEmail.model_json_schema()["properties"]),
                tuple(CaseSummary.model_json_schema()["properties"]),
            ],
        )

    def test_rejects_generated_email_that_does_not_match_its_schema(self):
        class InvalidEmailLLM(FakeLLM):
            def generate_json(self, prompt, schema):
                if "greeting" in schema["properties"]:
                    return {"greeting": "Dear Maya"}
                return super().generate_json(prompt, schema)

        with self.assertRaisesRegex(ValueError, "acknowledgment"):
            ComplaintWorkflow(InvalidEmailLLM()).process("The internet connection keeps dropping.")

    def test_txt_loader_and_empty_document_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.txt"
            path.write_text("A customer complaint.", encoding="utf-8")
            self.assertEqual(extract_text(path), "A customer complaint.")
            path.write_text("  ", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no extractable text"):
                extract_text(path)

    def test_docx_loader_extracts_paragraphs_and_tables(self):
        from docx import Document

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.docx"
            document = Document()
            document.add_paragraph("Customer reports an issue.")
            table = document.add_table(rows=1, cols=1)
            table.cell(0, 0).text = "Status: Open"
            document.save(path)

            text = extract_text(path)

            self.assertIn("Customer reports an issue.", text)
            self.assertIn("Status: Open", text)

    def test_report_contains_success_and_failure_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = OutputWriter(Path(directory) / "output")
            success = ProcessingResult(
                source_file="case.txt",
                status="success",
                case=ComplaintCase.model_validate(CASE_DATA),
                customer_email=CustomerEmail.model_validate(EMAIL_DATA),
                case_summary=CaseSummary.model_validate(SUMMARY_DATA),
            )
            writer.write_success(success)
            saved = StructuredComplaintOutput.model_validate_json(
                (writer.structured_dir / "case_txt.json").read_text(encoding="utf-8")
            )
            self.assertEqual(saved.customer_email, success.customer_email)
            self.assertEqual(saved.case_summary, success.case_summary)
            self.assertEqual(
                (writer.emails_dir / "case_txt.txt").read_text(encoding="utf-8").strip(),
                success.customer_email.render(),
            )
            self.assertEqual(
                (writer.summaries_dir / "case_txt.txt").read_text(encoding="utf-8").strip(),
                success.case_summary.render(),
            )
            failed = ProcessingResult(source_file="broken.pdf", status="failed", error="Unreadable PDF")
            report = writer.write_report([success, failed])

            contents = report.read_text(encoding="utf-8-sig")
            self.assertIn("case.txt,success", contents)
            self.assertIn("broken.pdf,failed", contents)
            self.assertIn("Unreadable PDF", contents)
            self.assertIn("Dear Maya", contents)
            self.assertIn("Case overview", contents)


    def test_load_completed_recovers_only_fully_saved_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = OutputWriter(Path(directory) / "output")
            writer.write_success(
                ProcessingResult(
                    source_file="done.txt",
                    status="success",
                    case=ComplaintCase.model_validate(CASE_DATA),
                    customer_email=CustomerEmail.model_validate(EMAIL_DATA),
                    case_summary=CaseSummary.model_validate(SUMMARY_DATA),
                )
            )
            (writer.structured_dir / "partial_txt.json").write_text(json.dumps(CASE_DATA), encoding="utf-8")

            completed = writer.load_completed(["done.txt", "partial.txt", "new.txt"])

            self.assertEqual(list(completed), ["done.txt"])
            self.assertEqual(completed["done.txt"].case.customer_name, "Maya Patel")
            self.assertEqual(completed["done.txt"].customer_email, CustomerEmail.model_validate(EMAIL_DATA))
            self.assertEqual(completed["done.txt"].case_summary, CaseSummary.model_validate(SUMMARY_DATA))


class IngestionTests(unittest.TestCase):
    def test_discover_documents_filters_and_sorts_supported_files(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            for name in ["b.TXT", "a.pdf", "~$lock.docx", ".hidden.txt", "notes.csv"]:
                (data / name).write_text("x", encoding="utf-8")
            (data / "subfolder.txt").mkdir()

            names = [path.name for path in discover_documents(data)]

            self.assertEqual(names, ["a.pdf", "b.TXT"])

    def test_discover_documents_raises_for_missing_folder(self):
        with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
            discover_documents(Path("definitely-missing-folder-for-tests"))

    def test_txt_falls_back_to_windows_1252(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.txt"
            path.write_bytes("Caf\u00e9 complaint \u2014 refund requested".encode("cp1252"))

            self.assertEqual(extract_text(path), "Caf\u00e9 complaint \u2014 refund requested")

    def test_corrupt_pdf_raises_readable_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.pdf"
            path.write_bytes(b"this is not a pdf")

            with self.assertRaisesRegex(ValueError, "Could not read PDF file"):
                extract_text(path)


class TransformersClientTests(unittest.TestCase):
    def test_generates_text_with_cpu_model_and_decodes_only_new_tokens(self):
        class FakeInputIds:
            shape = (1, 3)

        class FakeTokenizer:
            chat_template = "template"
            eos_token_id = 0

            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                return "formatted prompt"

            def __call__(self, prompt, return_tensors):
                return {"input_ids": FakeInputIds()}

            def decode(self, tokens, skip_special_tokens):
                self.decoded_tokens = tokens
                return " Generated text "

        class FakeModel:
            def to(self, device):
                self.device = device
                return self

            def eval(self):
                return self

            def generate(self, **kwargs):
                return [[1, 2, 3, 4, 5]]

        tokenizer = FakeTokenizer()
        model = FakeModel()
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda name: tokenizer)
        transformers.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda name: model)
        torch = types.ModuleType("torch")
        torch.inference_mode = nullcontext

        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            result = TransformersClient(model_name="test-model").generate_text("Write an email.")

        self.assertEqual(result, "Generated text")
        self.assertEqual(model.device, "cpu")
        self.assertEqual(tokenizer.decoded_tokens, [4, 5])
        self.assertEqual(tokenizer.messages[0]["content"], "Write an email.")

    def test_generate_json_adds_schema_and_parses_response(self):
        client = TransformersClient()
        schema = {"type": "object", "properties": {"status": {"type": "string"}}}
        with patch.object(client, "_generate", return_value='{"status":"Open"}') as generate:
            result = client.generate_json("Extract the status.", schema)

        self.assertEqual(result, {"status": "Open"})
        self.assertIn(json.dumps(schema, ensure_ascii=False, indent=2), generate.call_args.args[0])

    def test_generate_json_reports_invalid_model_output(self):
        client = TransformersClient()
        with patch.object(client, "_generate", return_value="not json"):
            with self.assertRaisesRegex(RuntimeError, "returned invalid JSON"):
                client.generate_json("Extract the status.", {})


if __name__ == "__main__":
    unittest.main()
