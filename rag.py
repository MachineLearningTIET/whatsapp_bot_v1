import os
import re
import asyncpg
from openai import AsyncOpenAI
from pgvector.asyncpg import register_vector

openai_client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
_pool: asyncpg.Pool | None = None

EMBED_MODEL = "text-embedding-3-small"
MIN_SIMILARITY = 0.28

PROGRAM_PATTERNS: dict[str, re.Pattern] = {
    "undergrad": re.compile(
        r"\b(undergrad\w*|ug|bachelor\w*|b\.?tech|b\.?sc|b\.?a|b\.?com|bba|bca)\b",
        re.IGNORECASE,
    ),
    "postgrad": re.compile(
        r"\b(postgrad\w*|pg|master\w*|m\.?tech|m\.?sc|m\.?a|m\.?com|mba|mca)\b",
        re.IGNORECASE,
    ),
    "phd": re.compile(
        r"\b(ph\.?d|doctor\w*|doctoral|research scholar)\b",
        re.IGNORECASE,
    ),
}


def detect_target_folders(user_query: str) -> list[str] | None:
    """
    Detect if the query targets undergrad, postgrad, or phd.
    If detected, include that folder AND 'others' (hostel, rules, payment, activities).
    Returns None to search all folders when no specific degree is mentioned.
    """
    matched = [
        folder for folder, pattern in PROGRAM_PATTERNS.items() if pattern.search(user_query)
    ]
    if len(matched) == 1:
        return [matched[0], "others"]
    return None


async def get_pool() -> asyncpg.Pool:
    global _pool
    if _pool is None:
        db_url = os.environ.get("DATABASE_URL_PRIVATE") or os.environ["DATABASE_URL"]

        async def init_conn(conn: asyncpg.Connection):
            await register_vector(conn)

        _pool = await asyncpg.create_pool(
            dsn=db_url,
            min_size=1,
            max_size=5,
            init=init_conn,
        )
    return _pool


async def search_knowledge_base(user_query: str, top_k: int = 6) -> str:
    embedding_resp = await openai_client.embeddings.create(
        model=EMBED_MODEL,
        input=user_query,
    )
    query_vector = embedding_resp.data[0].embedding
    target_folders = detect_target_folders(user_query)

    pool = await get_pool()
    async with pool.acquire() as conn:
        if target_folders:
            # Search matching program folder + 'others' (hostel, rules, payment, etc.)
            rows = await conn.fetch(
                """
                SELECT file_path, subfolder, chunk_index, content,
                       1 - (embedding <=> $1) AS similarity
                FROM document_chunks
                WHERE split_part(subfolder, '/', 1) ILIKE ANY($2::text[])
                ORDER BY embedding <=> $1
                LIMIT $3
                """,
                query_vector,
                target_folders,
                top_k,
            )
        else:
            rows = await conn.fetch(
                """
                SELECT file_path, subfolder, chunk_index, content,
                       1 - (embedding <=> $1) AS similarity
                FROM document_chunks
                ORDER BY embedding <=> $1
                LIMIT $2
                """,
                query_vector,
                top_k,
            )

    if not rows:
        return "No matching documents found in the database."

    relevant_blocks: list[str] = []
    for row in rows:
        if row["similarity"] < MIN_SIMILARITY:
            continue
        top_folder = row["subfolder"].split("/")[0].upper()
        header = (
            f"[Category: {top_folder} | Folder: {row['subfolder']} | "
            f"File: {row['file_path']} | Section: {row['chunk_index'] + 1}]"
        )
        relevant_blocks.append(f"{header}\n{row['content']}")

    if not relevant_blocks:
        return "No sufficiently relevant documents found for this query."

    return "\n\n---\n\n".join(relevant_blocks)
