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
