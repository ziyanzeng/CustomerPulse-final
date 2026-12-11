from dataclasses import dataclass, asdict
from typing import Optional

CATEGORIES = ("product_interest", "purchase_plan", "follow_up", "quote_request", "order_placement", "complaint", "regular", "junk")

@dataclass(frozen=True)
class Email:
    email_id: str
    customer_id: str
    date: str
    subject: str
    body: str

@dataclass(frozen=True)
class Finding:
    email_id: str
    customer_id: str
    date: str
    category: str
    evidence: str
    start: int
    end: int
    products: tuple[str, ...] = ()
    quantity: Optional[str] = None
    timing: Optional[str] = None

    def to_dict(self):
        return asdict(self)

@dataclass(frozen=True)
class CustomerSummary:
    customer_id: str
    sections: dict[str, list[Finding]]
