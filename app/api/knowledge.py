from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.rag_service import (
    add_documents_to_kb,
    TEXT_SPLITTER,
    clear_knowledge_base,
    list_knowledge_sources,
    delete_document_by_source,
)
import tempfile
import os
import traceback
import mammoth
import pandas as pd
import pdfplumber

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


def extract_text_from_docx(file_path: str) -> str:
    with open(file_path, "rb") as f:
        result = mammoth.extract_raw_text(f)
        return result.value or ""


def extract_text_from_xlsx(file_path: str) -> str:
    df = pd.read_excel(file_path, sheet_name=None, engine="openpyxl")
    all_text: list[str] = []
    for _, sheet_df in df.items():
        for row in sheet_df.astype(str).values:
            all_text.append(" ".join(str(cell) for cell in row))
    return "\n".join(all_text)


def extract_text_from_pdf(file_path: str) -> str:
    with pdfplumber.open(file_path) as pdf:
        text = "\n".join([page.extract_text() or "" for page in pdf.pages])
    return text


def decode_text_file(content: bytes) -> str:
    for encoding in ("utf-8", "gbk"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="ignore")


@router.get("/list")
async def list_knowledge():
    return {"status": "success", "data": list_knowledge_sources()}


@router.delete("/delete")
async def delete_document(filename: str):
    deleted = delete_document_by_source(filename)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"未找到文档：{filename}")
    return {"status": "success", "message": f"已删除文档：{filename}"}


@router.delete("/clear")
async def clear_knowledge():
    try:
        clear_knowledge_base()
        return {"status": "success", "message": "知识库已清空"}
    except Exception as e:
        print(f"清空异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename
    if not filename:
        raise HTTPException(status_code=400, detail="缺少文件名")

    content = await file.read()
    ext = os.path.splitext(filename)[1].lower()
    allowed_ext = [".txt", ".md", ".docx", ".xlsx", ".pdf"]
    if ext not in allowed_ext:
        raise HTTPException(
            status_code=400, detail=f"不支持的文件格式，支持: {', '.join(allowed_ext)}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        if ext in [".txt", ".md"]:
            text = decode_text_file(content)
        elif ext == ".docx":
            text = extract_text_from_docx(tmp_path)
        elif ext == ".xlsx":
            text = extract_text_from_xlsx(tmp_path)
        elif ext == ".pdf":
            text = extract_text_from_pdf(tmp_path)
        else:
            raise HTTPException(status_code=400, detail="不支持的文件类型")

        if not text or not text.strip():
            raise HTTPException(status_code=400, detail="文档为空或无法提取文本")

        chunks = TEXT_SPLITTER.split_text(text)
        chunks = [chunk for chunk in chunks if chunk.strip()]
        if not chunks:
            raise HTTPException(status_code=400, detail="无有效内容")

        delete_document_by_source(filename)
        metadatas = [{"source": filename, "chunk": i}
                     for i in range(len(chunks))]
        add_documents_to_kb(chunks, metadatas)

        return {"status": "success", "message": f"成功添加 {len(chunks)} 个片段"}

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
