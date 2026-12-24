from pydantic import BaseModel, Field
from typing import Dict, List


class DatasetInfo(BaseModel):

    dataset_name: str

    total_rows: int = Field(ge=1)

    columns: List[str]


class QualityResult(BaseModel):

    dataset_name: str

    overall_score: float = Field(
        ge=0,
        le=100
    )

    dimension_scores: Dict[str, float]

    recommendations: List[str] = []