from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ComplaintCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_name: Optional[str] = Field(description="Customer's full name, or null if absent")
    email: Optional[str] = Field(description="Customer's email address, or null if absent")
    phone_number: Optional[str] = Field(description="Customer's phone number, or null if absent")
    complaint_category: str = Field(description="Short category for the complaint, or 'Unknown'")
    issue_description: str = Field(description="Concise description based only on the document")
    resolution_provided: str = Field(description="Resolution stated in the document, or 'None stated'")
    complaint: bool = Field(description="Whether the document describes a customer complaint")
    escalation_required: bool = Field(description="Whether escalation is required or requested")
    supporting_document_available: bool = Field(description="Whether supporting material is mentioned or provided")
    overall_case_status: str = Field(description="Current case status, or 'Unknown'")


class CustomerEmail(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    greeting: str = Field(min_length=1, description="Email greeting")
    acknowledgment: str = Field(min_length=1, description="Acknowledgment and summary of the issue")
    resolution_or_review: str = Field(
        min_length=1,
        description="Documented resolution, or a statement that the case is being reviewed",
    )
    sign_off: str = Field(min_length=1, description="Professional email sign-off")

    def render(self):
        return "\n\n".join(
            (self.greeting, self.acknowledgment, self.resolution_or_review, self.sign_off)
        )


class CaseSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    case_overview: str = Field(min_length=1, description="Brief overview of the case")
    key_issue: str = Field(min_length=1, description="Main issue reported")
    action_taken: str = Field(min_length=1, description="Action already documented, or 'None stated'")
    current_status: str = Field(min_length=1, description="Documented status, or 'Unknown'")
    recommended_next_action: str = Field(
        min_length=1,
        description="Reasonable next step, clearly not presented as already completed",
    )

    def render(self):
        return "\n".join(
            (
                "Case overview: {}".format(self.case_overview),
                "Key issue: {}".format(self.key_issue),
                "Action taken: {}".format(self.action_taken),
                "Current status: {}".format(self.current_status),
                "Recommended next action: {}".format(self.recommended_next_action),
            )
        )


class StructuredComplaintOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case: ComplaintCase
    customer_email: CustomerEmail
    case_summary: CaseSummary


class ProcessingResult(BaseModel):
    source_file: str
    status: str
    case: Optional[ComplaintCase] = None
    customer_email: Optional[CustomerEmail] = None
    case_summary: Optional[CaseSummary] = None
    error: Optional[str] = None
