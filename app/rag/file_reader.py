from io import BytesIO

from fastapi import HTTPException, UploadFile
from langchain_core.documents import Document
from pypdf import PdfReader
from docx import Document as DocxDocument

async def read_file_to_bytes(file: UploadFile) -> bytes:
    content = await file.read()
    return content

def read_file_to_documents(content:bytes,filename:str,suffix:str) -> list[Document]:
    if suffix in [".txt", ".md"]:
        text = content.decode("utf-8")
        return [
            Document(
                page_content=text,
                metadata={
                    "file_name": filename,
                    "file_type": suffix,
                },
            )
        ]

    if suffix == ".pdf":
        return pdf_bytes_to_documents(content,filename)

    if suffix == ".docx":
        return docx_bytes_to_documents(content,filename)

    raise HTTPException(status_code=400, detail=f"暂不支持的文件类型：{suffix}")


def pdf_bytes_to_documents(content: bytes, filename: str) -> list[Document]:
    """
    PDF bytes -> Document 列表
    一页一个 Document。
    """
    reader = PdfReader(BytesIO(content))
    docs = []
    for page_index, page in enumerate(reader.pages):
        text = page.extract_text()

        if not text:
            continue

        docs.append(
            Document(
                page_content=text,
                metadata={
                    "file_name": filename,
                    "file_type": ".pdf",
                    "page": page_index + 1,
                },
            )
        )

    return docs


def docx_bytes_to_documents(content: bytes, filename: str) -> list[Document]:
    """
    DOCX bytes -> Document 列表
    先简单合成一个 Document。
    """
    docx = DocxDocument(BytesIO(content))

    paragraphs = []

    for paragraph in docx.paragraphs:
        text = paragraph.text.strip()
        if text:
            paragraphs.append(text)

    text = "\n".join(paragraphs)

    return [
        Document(
            page_content=text,
            metadata={
                "file_name": filename,
                "file_type": ".docx",
            },
        )
    ]
