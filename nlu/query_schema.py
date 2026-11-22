"""Public retrieval contract and a smaller model-facing extraction contract."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
Money = Annotated[int | float, Field(ge=0, allow_inf_nan=False)]
Intent = Literal["product_search", "product_discovery", "unclear", "out_of_scope"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Preference(Record):
    """A retrieval concept supported by a literal quote from the original query."""
    attribute: Text
    value: Text
    evidence: Text
    basis: Literal["explicit", "inferred"]
    scope: Text | None = None


class Semantics(Record):
    intent: Intent
    multiple_products: bool
    product_categories: list[Text] = Field(default_factory=list)
    brand_include: list[Text] = Field(default_factory=list)
    brand_exclude: list[Text] = Field(default_factory=list)
    hard_constraints: list[Preference] = Field(default_factory=list)
    soft_preferences: list[Preference] = Field(default_factory=list)
    intended_use: list[Preference] = Field(default_factory=list)
    satisfaction_preferences: list[Preference] = Field(default_factory=list)
    search_phrases: list[Text] = Field(default_factory=list)
    ambiguities: list[Text] = Field(default_factory=list)
    needs_clarification: bool = False
    confidence: Annotated[float, Field(ge=0, le=1)]


class PriceMention(Record):
    expression: Text
    kind: Literal["maximum", "minimum", "range", "exact", "approximate", "uncertain"]
    lower_inclusive: bool | None = None
    upper_inclusive: bool | None = None


class Extraction(Semantics):
    # Required even when null so truncated responses cannot imply "no budget".
    price: PriceMention | None


class StructuredQuery(Semantics):
    original_query: Text
    normalized_query: Text
    min_price: Money | None = None
    max_price: Money | None = None
    min_price_inclusive: bool | None = None
    max_price_inclusive: bool | None = None
    price_currency: Literal["TOMAN"] | None = None
    price_unit: Literal["base"] | None = None
    price_expression: Text | None = None

    @model_validator(mode="after")
    def consistent(self):
        for bound, inclusive in ((self.min_price, self.min_price_inclusive),
                                 (self.max_price, self.max_price_inclusive)):
            if (bound is None) != (inclusive is None):
                raise ValueError("Each bound requires an inclusion flag.")
        has_price = self.min_price is not None or self.max_price is not None
        if has_price != bool(self.price_unit) or has_price != bool(self.price_currency):
            raise ValueError("Resolved prices require currency and unit.")
        if has_price and not self.price_expression:
            raise ValueError("Resolved prices require source evidence.")
        if self.min_price is not None and self.max_price is not None:
            if self.min_price > self.max_price or (
                self.min_price == self.max_price
                and not (self.min_price_inclusive and self.max_price_inclusive)
            ):
                raise ValueError("Price range is empty.")
        if self.ambiguities and not self.needs_clarification:
            raise ValueError("Unresolved ambiguities require clarification.")
        return self
