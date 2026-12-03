from backend.services.database import (
    init_db,
    save_resume,
    get_resume
)

def test_database():
    init_db()

    resume_id = save_resume(
        filename="test_resume.pdf",
        text="Python FastAPI LangGraph"
    )

    result = get_resume(resume_id)

    assert result is not None
    assert result["filename"] == "test_resume.pdf"

    print("数据库测试成功")
    print(result)

if __name__ == "__main__":
    test_database()
