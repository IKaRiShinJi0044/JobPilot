from pydantic import BaseModel, Field

class ResumeInfo(BaseModel):
    name: str | None = None

    education: list[str] = Field(default_factory=list)

    skills: list[str] = Field(default_factory=list)

    projects: list[str] = Field(default_factory=list)

    internships: list[str] = Field(default_factory=list)


class ResumeResponse(BaseModel):
    resume_id: int
    filename: str
    text_length: int
    status: str = "success"

####################创建 Pydantic 数据模型#########################
from typing import Literal
from pydantic import BaseModel, Field

class SkillAnalysis(BaseModel):
    name: str
    status: Literal[
        "listed",
        "evidenced",
        "unverified",
        "recommended"
    ]
    evidence: str

class PositionRecommendation(BaseModel):
    name: str
    reason: str
    risk: str

class ResumeAnalysis(BaseModel):
    candidate_name: str
    skills: list[SkillAnalysis]
    recommended_positions: list[PositionRecommendation]
    missing_information: list[str]
    overall_summary: str