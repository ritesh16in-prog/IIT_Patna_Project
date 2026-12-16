from concurrent.futures import ThreadPoolExecutor

from .models import CaseSummary, ComplaintCase, CustomerEmail


class ComplaintWorkflow:
    def __init__(self, llm_client):
        self.llm = llm_client

    def extract_case(self, document_text):
        prompt = (
            "Extract the requested customer complaint case fields from the source document. "
            "Use only facts present in the document. Use null for missing name/contact fields, "
            "'Unknown' for an unknown category or status, and 'None stated' when no resolution "
            "is mentioned. Do not infer that a complaint, escalation, or supporting document "
            "exists without evidence. Return only data matching this JSON schema.\n\n"
            "SOURCE DOCUMENT:\n{}".format(document_text)
        )
        data = self.llm.generate_json(prompt, ComplaintCase.model_json_schema())
        return ComplaintCase.model_validate(data)

    def generate_customer_email(self, document_text, case):
        prompt = (
            "Write a concise, professional customer email using only the facts in the source "
            "document and extracted case below. Address the customer by name when available, "
            "otherwise use 'Dear Customer'. Acknowledge and summarize the issue, then state "
            "only the documented resolution and current status. If no resolution is stated, "
            "say that the case is being reviewed and do not promise an outcome or timeline. "
            "Do not invent names, dates, actions, policies, or contact details. Return a JSON "
            "object with greeting, acknowledgment, resolution_or_review, and sign_off fields.\n\n"
            "EXTRACTED CASE:\n{}\n\nSOURCE DOCUMENT:\n{}".format(
                case.model_dump_json(indent=2), document_text
            )
        )
        data = self.llm.generate_json(prompt, CustomerEmail.model_json_schema())
        return CustomerEmail.model_validate(data)

    def generate_case_summary(self, document_text, case):
        prompt = (
            "Write a concise internal case summary with these headings: Case overview, Key "
            "issue, Action taken, Current status, Recommended next action. Use only facts in "
            "the source document and extracted case. Clearly label unknown or unstated "
            "information. Recommend a reasonable next step without presenting it as an action "
            "already taken. Do not invent facts. Return a JSON object with case_overview, "
            "key_issue, action_taken, current_status, and recommended_next_action fields.\n\n"
            "EXTRACTED CASE:\n{}\n\nSOURCE DOCUMENT:\n{}".format(
                case.model_dump_json(indent=2), document_text
            )
        )
        data = self.llm.generate_json(prompt, CaseSummary.model_json_schema())
        return CaseSummary.model_validate(data)

    def process(self, document_text):
        case = self.extract_case(document_text)
        with ThreadPoolExecutor(max_workers=2) as executor:
            email_future = executor.submit(self.generate_customer_email, document_text, case)
            summary_future = executor.submit(self.generate_case_summary, document_text, case)
            customer_email = email_future.result()
            case_summary = summary_future.result()
        return case, customer_email, case_summary
