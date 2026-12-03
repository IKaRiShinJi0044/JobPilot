from fastapi import APIRouter, UploadFile, File, HTTPException

from backend.services.pdf_service import extract_pdf_text
from backend.services.database import save_resume, get_resume

router = APIRouter(
    prefix="/resume",
    tags=["Resume"]
)

MAX_FILE_SIZE = 10 * 1024 * 1024

@router.post("/upload")
async def upload_resume(
    file: UploadFile = File(...)
):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="文件名不能为空"
        )

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="目前只支持PDF文件"
        )

    content = await file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="文件不能超过10MB"
        )

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="文件内容不是有效的PDF格式"
        )

    try:
        text = extract_pdf_text(content)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    resume_id = save_resume(
        filename=file.filename,
        text=text
    )

    return {
        "resume_id": resume_id,
        "filename": file.filename,
        "text_length": len(text),
        "status": "success"
    }

@router.get("/{resume_id}")
def read_resume(resume_id: int):
    resume = get_resume(resume_id)

    if resume is None:
        raise HTTPException(
            status_code=404,
            detail="简历不存在"
        )

    return resume