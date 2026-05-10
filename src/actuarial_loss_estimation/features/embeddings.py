"""OpenAI text embeddings for ClaimDescription (async, batched)."""
from __future__ import annotations

import asyncio

import numpy as np
from tqdm.auto import tqdm

DEFAULT_MODEL = "text-embedding-3-small"
DEFAULT_BATCH_SIZE = 500
DEFAULT_MAX_CONCURRENT = 10


async def _embed_batch(sem: asyncio.Semaphore, batch: list[str], model: str, client, pbar: tqdm) -> list[list[float]]:
    async with sem:
        response = await client.embeddings.create(model=model, input=batch)
        pbar.update(len(batch))
        return [item.embedding for item in response.data]


async def embed_texts_async(
    texts: list[str],
    model: str = DEFAULT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_concurrent: int = DEFAULT_MAX_CONCURRENT,
    desc: str = "embedding",
    client=None,
) -> np.ndarray:
    """Embed *texts* via the OpenAI API with concurrent batches."""
    if client is None:
        from openai import AsyncOpenAI  # local import keeps openai optional at import time
        client = AsyncOpenAI()  # reads OPENAI_API_KEY

    batches = [texts[i: i + batch_size] for i in range(0, len(texts), batch_size)]
    sem = asyncio.Semaphore(max_concurrent)

    with tqdm(total=len(texts), unit="text", desc=desc) as pbar:
        tasks = [_embed_batch(sem, batch, model, client, pbar) for batch in batches]
        results = await asyncio.gather(*tasks)

    flat = [emb for batch_embs in results for emb in batch_embs]
    return np.array(flat, dtype=np.float32)


def embed_texts(
    texts: list[str],
    model: str = DEFAULT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_concurrent: int = DEFAULT_MAX_CONCURRENT,
    desc: str = "embedding",
) -> np.ndarray:
    """Sync wrapper around `embed_texts_async`."""
    return asyncio.run(
        embed_texts_async(
            texts, model=model, batch_size=batch_size, max_concurrent=max_concurrent, desc=desc
        )
    )
