from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.rag_service import add_documents_to_kb, TEXT_SPLITTER, vector_store, clear_knowledge_base
import tempfile
import os
import mammoth
import pandas as pd
import pdfplumber

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


def extract_text_from_docx(file_path: str) -> str:
    with open(file_path, "rb") as f:
        result = mammoth.extract_raw_text(f)
        return result.value or ""


def extract_text_from_xlsx(file_path: str) -> str:
    df = pd.read_excel(file_path, sheet_name=None, engine='openpyxl')
    all_text = []
    for sheet_name, sheet_df in df.items():
        for row in sheet_df.astype(str).values:
            all_text.append(" ".join(row))
    return "\n".join(all_text)


def extract_text_from_pdf(file_path: str) -> str:
    with pdfplumber.open(file_path) as pdf:
        text = "\n".join([page.extract_text() or "" for page in pdf.pages])
    return text

# ---------- 获取知识库列表 ----------


@router.get("/list")
async def list_knowledge():
    try:
        all_metadata = vector_store.get()["metadatas"]
    except Exception:
        # 任何异常都视为空库
        return {"status": "success", "data": []}

    # 统计
    doc_count = {}
    for meta in all_metadata:
        source = meta.get("source", "未知文件")
        doc_count[source] = doc_count.get(source, 0) + 1
    result = [{"filename": k, "chunks": v} for k, v in doc_count.items()]
    return {"status": "success", "data": result}

# ---------- 删除单个文档 ----------


@router.delete("/delete")
async def delete_document(filename: str):
    """
    删除指定文件名的所有片段
    """
    # 删除所有 source 等于 filename 的向量
    vector_store.delete(where={"source": filename})
    return {"status": "success", "message": f"已删除文档：{filename}"}

# ---------- 清空知识库 ----------


@router.delete("/clear")
async def clear_knowledge():
    try:
        clear_knowledge_base()
        return {"status": "success", "message": "知识库已清空"}
    except Exception as e:
        print(f"清空异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ---------- 上传文档 ----------


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    print("=== 开始处理上传 ===")
    content = await file.read()
    print(f"文件大小: {len(content)} 字节")

    ext = os.path.splitext(file.filename)[1].lower()
    allowed_ext = ['.txt', '.md', '.docx', '.xlsx', '.pdf']
    if ext not in allowed_ext:
        raise HTTPException(
            status_code=400, detail=f"不支持的文件格式，支持: {', '.join(allowed_ext)}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        if ext in ['.txt', '.md']:
            text = content.decode('utf-8')
        elif ext == '.docx':
            text = extract_text_from_docx(tmp_path)
        elif ext == '.xlsx':
            text = extract_text_from_xlsx(tmp_path)
        elif ext == '.pdf':
            text = extract_text_from_pdf(tmp_path)
        else:
            raise HTTPException(status_code=400, detail="不支持的文件类型")

        if not text or not text.strip():
            raise HTTPException(status_code=400, detail="文档为空或无法提取文本")

        chunks = TEXT_SPLITTER.split_text(text)
        chunks = [chunk for chunk in chunks if chunk.strip()]
        if not chunks:
            raise HTTPException(status_code=400, detail="无有效内容")

        metadatas = [{"source": file.filename, "chunk": i}
                     for i in range(len(chunks))]
        result = add_documents_to_kb(chunks, metadatas)

        return {"status": "success", "message": f"成功添加 {len(chunks)} 个片段"}

    except Exception as e:
        print(f"❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
