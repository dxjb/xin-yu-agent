from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_fa_documents(docs: list[Document]) -> list[Document]:
    """
    Document 列表 -> chunk Document 列表
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=[
            "\n\n",
            "\n",
            "。",
            "！",
            "？",
            "；",
            "，",
            " ",
            "",
        ],
    )

    chunks = splitter.split_documents(docs)

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index

    return chunks

def split_documents(docs: list[Document]) -> list[Document]:
    """
    Document 列表 -> chunk Document 列表
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=220,
        chunk_overlap=40,
        separators=[
            "\n\n",
            "\n",
            "。",
            "！",
            "？",
            "；",
            "，",
            " ",
            "",
        ],
    )

    chunks = splitter.split_documents(docs)

    return chunks