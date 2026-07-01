from pathlib import Path
from langchain_core.documents import Document

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.postgres.session import AsyncSessionLocal
from app.rag.file_reader import read_file_to_documents, read_file_to_bytes
from app.rag.get_embedding import get_embedding
from app.rag.split_documents import split_documents, split_fa_documents
from app.service.knowledge_service import KnowledgeService

router = APIRouter()


@router.post("/rag/upload")
async def upload_rag_file(file: UploadFile = File(...)):
    bytes_string = await read_file_to_bytes(file)
    doc_hash = KnowledgeService.get_hash(bytes_string)
    filename = file.filename or "unknown"
    suffix = Path(filename).suffix.lower()
    async with AsyncSessionLocal() as db:
        knowledge_service = KnowledgeService(db)
        doc_exist = await knowledge_service.check_doc_hash(doc_hash)
        if doc_exist:
            raise HTTPException(status_code=409, detail="文档已经存在,请勿重复提交!")

    try:
        fa_documents = read_file_to_documents(bytes_string,filename,suffix)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    fa_chunks = split_fa_documents(fa_documents)
    async with AsyncSessionLocal() as db:
        knowledge_service = KnowledgeService(db)
        for fa_chunk in fa_chunks:
            fa_chunk_content = fa_chunk.page_content
            fa_chunk_hash = KnowledgeService.get_hash(fa_chunk_content.encode('utf-8'))
            fa_chunk_exist = await knowledge_service.check_fa_chunk_hash(fa_chunk_hash)
            await db.rollback()
            if fa_chunk_exist:
                continue
            else:
                records=[]
                documents = [Document(page_content=fa_chunk_content)]
                chunks = split_documents(documents)
                for chunk in chunks:
                    embedding = await get_embedding(chunk.page_content)
                    chunk_hash = KnowledgeService.get_hash((fa_chunk_hash+chunk.page_content).encode('utf-8'))
                    records.append({
                        "chunk_hash" : chunk_hash,
                        "doc_hash" : doc_hash,
                        "fa_chunk_hash" : fa_chunk_hash,
                        "content" : chunk.page_content,
                        "embedding" : embedding
                    })
                async with db.begin():
                    await knowledge_service.insert_fa_chunk(
                        fa_chunk_hash=fa_chunk_hash,
                        content=fa_chunk_content,
                        title=filename,
                        metadata=fa_chunk.metadata
                    )

                    await knowledge_service.insert_es_task(
                        fa_chunk_hash=fa_chunk_hash,
                        document={
                            "title": filename,
                            "content": fa_chunk_content
                        }
                    )

                    for record in records:
                        await knowledge_service.insert_chunk(**record)

    return {
        "message": "上传并入库成功",
        "filename": file.filename,
        "chunks": len(fa_chunks),
    }
