from backend.schemas.resume import ResumeInfo

def test_resume_info():
    resume = ResumeInfo(
        name="张三",
        education=["人工智能本科"],
        skills=["Python", "机器学习"],
        projects=["智能问答系统"]
    )

    assert resume.name == "张三"
    assert "Python" in resume.skills

    print(resume.model_dump())

if __name__ == "__main__":
    test_resume_info()