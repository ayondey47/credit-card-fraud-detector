from pydantic import BaseModel, field_validator

VALID_MERCHANTS = {
    'grocery', 'gas_station', 'restaurant', 'online_retail',
    'atm', 'online_gambling', 'travel', 'electronics'
}

class Transaction(BaseModel):
    transaction_id: str
    customer_id: str
    timestamp: str
    amount: float
    merchant_category: str
    is_international: int
    account_age_days: int

    @field_validator('amount')
    @classmethod
    def amount_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError('amount must be positive')
        return v

    @field_validator('merchant_category')
    @classmethod
    def valid_merchant(cls, v: str) -> str:
        if v not in VALID_MERCHANTS:
            raise ValueError(f'unknown merchant_category: {v}')
        return v
