
import fitz


def extract_pdf_text(file_bytes: bytes) -> str:
####################从PDF字节内容中提取文本#######################
    try:
        with fitz.open(
            stream=file_bytes,
            filetype="pdf"
        ) as pdf:
            pages = []

            for page in pdf:
                text = page.get_text("text")
                pages.append(text)

            result = "\n".join(pages).strip()

            if not result:
                raise ValueError(
                    "PDF中没有提取到文本，可能是扫描件"
                )

            return result

    except Exception as exc:
        raise ValueError(
            f"PDF解析失败：{exc}"
        ) from exc
