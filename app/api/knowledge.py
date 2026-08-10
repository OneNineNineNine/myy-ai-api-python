from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.rag_service import add_documents_to_kb, TEXT_SPLITTER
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


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    print("=== 开始处理上传 ===")
    print("1️⃣ 收到上传请求")
    content = await file.read()
    print(f"2️⃣ 文件大小: {len(content)} 字节")

    ext = os.path.splitext(file.filename)[1].lower()
    print(f"3️⃣ 扩展名: {ext}")

    allowed_ext = ['.txt', '.md', '.docx', '.xlsx', '.pdf']
    if ext not in allowed_ext:
        raise HTTPException(
            status_code=400, detail=f"不支持的文件格式，支持: {', '.join(allowed_ext)}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name
    print(f"4️⃣ 临时文件: {tmp_path}")

    try:
        # ---------- 提取文本 ----------
        if ext in ['.txt', '.md']:
            print("5a. 处理 txt/md")
            text = content.decode('utf-8')
        elif ext == '.docx':
            print("5b. 处理 docx")
            text = extract_text_from_docx(tmp_path)
        elif ext == '.xlsx':
            print("5c. 处理 xlsx")
            text = extract_text_from_xlsx(tmp_path)
        elif ext == '.pdf':
            print("5d. 处理 pdf")
            text = extract_text_from_pdf(tmp_path)
        else:
            raise HTTPException(status_code=400, detail="不支持的文件类型")

        print(f"6️⃣ 提取文本长度: {len(text)} 字符")
        if not text or not text.strip():
            raise HTTPException(status_code=400, detail="文档为空或无法提取文本")

        # ---------- 分割 ----------
        chunks = TEXT_SPLITTER.split_text(text)
        print(f"7️⃣ 分割前 {len(chunks)} 个片段")
        chunks = [chunk for chunk in chunks if chunk.strip()]
        print(f"8️⃣ 过滤后 {len(chunks)} 个有效片段")
        if not chunks:
            raise HTTPException(status_code=400, detail="无有效内容")

        # 打印前两个片段
        for i, chunk in enumerate(chunks[:2]):
            print(f"片段 {i}: {chunk[:50]}...")

        # ---------- 存储向量 ----------
        metadatas = [{"source": file.filename, "chunk": i}
                     for i in range(len(chunks))]
        print("9️⃣ 准备存储向量...")
        result = add_documents_to_kb(chunks, metadatas)
        print(f"🔟 存储完成: {result}")

        return {"status": "success", "message": f"成功添加 {len(chunks)} 个片段"}

    except UnicodeDecodeError:
        print("❌ 编码错误，尝试其他编码")
        try:
            text = content.decode('gbk')
            # 继续处理...
        except:
            raise HTTPException(status_code=400, detail="文件编码无法识别，请保存为 UTF-8")
    except Exception as e:
        print(f"❌ 异常: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
            print("临时文件已删除")
