#!/usr/bin/env python3
# /// script
# dependencies = ["openai>=2.29.0", "qdrant-client>=1.7.0", "python-dotenv>=1.0.0", "tqdm>=4.66.0"]
# ///
"""
Ingest LoCoMo dataset into Qdrant for evaluation.

Usage:
    uv run python eval/ingest_locomo.py

Reads .env.development for configuration.
Stores embeddings in Qdrant collection: locomo_eval
"""

import json
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import NAMESPACE_DNS, uuid5

from dotenv import load_dotenv
from openai import AzureOpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, PointStruct, VectorParams
from tqdm import tqdm

import asyncio

# ── sys.path setup for backend imports ───────────────────────
_repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root / "backend" / "packages" / "config" / "src"))
sys.path.insert(0, str(_repo_root / "backend" / "services" / "llm" / "src"))

from config.settings import Settings  # noqa: E402
from llm.embeddings import AbstractEmbeddingService, get_embedding_service  # noqa: E402

# ── Constants ────────────────────────────────────────────────
COLLECTION_NAME = "locomo_eval"
BATCH_SIZE = 50

# ── Configuration ────────────────────────────────────────────
env_path = _repo_root / ".env.development"
load_dotenv(env_path)


def check_env() -> None:
    """Verify all required environment variables are set."""
    settings = Settings()
    required = []
    if settings.qdrant_mode == "cloud":
        required.append("QDRANT_URL")
    if settings.embedding_provider == "azure":
        required.extend(["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"])
    elif settings.embedding_provider == "openai":
        required.append("OPENAI_API_KEY")

    missing = [v for v in required if not os.environ.get(v)]
    if missing:
        print(f"ERROR: Missing environment variables: {', '.join(missing)}")
        print("Set them in .env.development and re-run.")
        sys.exit(1)


# ── Helpers ──────────────────────────────────────────────────
SESSION_KEY_RE = re.compile(r"^session_(\d+)$")


def extract_turns(conversation: dict) -> list[dict]:
    """Extract all turns from all sessions in a conversation."""
    speaker_a = conversation["speaker_a"]
    speaker_b = conversation["speaker_b"]
    turns: list[dict] = []

    session_keys = sorted(
        (k for k in conversation if SESSION_KEY_RE.match(k)),
        key=lambda k: int(SESSION_KEY_RE.match(k).group(1)),  # type: ignore[union-attr]
    )

    for session_key in session_keys:
        session_num = SESSION_KEY_RE.match(session_key).group(1)  # type: ignore[union-attr]
        session_id = f"session_{session_num}"
        datetime_key = f"{session_id}_date_time"
        session_datetime = conversation.get(datetime_key, "")

        for turn in conversation[session_key]:
            turns.append(
                {
                    "session_id": session_id,
                    "session_datetime": session_datetime,
                    "dia_id": turn["dia_id"],
                    "speaker": turn["speaker"],
                    "text": turn["text"],
                    "speaker_a": speaker_a,
                    "speaker_b": speaker_b,
                }
            )

    return turns


def make_point_id(sample_id: str, dia_id: str) -> str:
    """Generate a deterministic UUID for a turn."""
    return str(uuid5(NAMESPACE_DNS, f"{sample_id}:{dia_id}"))


def embed_texts(embedding_service: AbstractEmbeddingService, texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts using the configured embedding service."""
    return asyncio.run(embedding_service.embed_batch(texts))


# ── Main ─────────────────────────────────────────────────────
def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Ingest LoCoMo dataset into Qdrant.")
    parser.add_argument("--collection", default=os.getenv("QDRANT_COLLECTION_NAME", COLLECTION_NAME), help="Qdrant collection name")
    parser.add_argument("--prefix-speaker", action="store_true", help="Prefix content with speaker name ('Speaker: text')")
    args = parser.parse_args()

    collection_name = args.collection
    prefix_speaker = args.prefix_speaker

    check_env()
    settings = Settings()
    embedding_service = get_embedding_service(settings)
    embedding_dimension = settings.embedding_dimension

    # Load dataset
    data_path = Path(__file__).resolve().parent / "data" / "locomo10.json"
    with open(data_path) as f:
        dataset: list[dict] = json.load(f)
    print(f"Loaded {len(dataset)} conversations from {data_path.name}")
    print(f"Target collection: {collection_name} (prefix_speaker={prefix_speaker})")

    # Connect to Qdrant
    if settings.qdrant_mode == "local":
        qdrant = QdrantClient(path=settings.qdrant_local_path)
    else:
        qdrant = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
        )

    # Create collection if not exists
    collections = [c.name for c in qdrant.get_collections().collections]
    if collection_name not in collections:
        qdrant.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=embedding_dimension,
                distance=Distance.COSINE,
            ),
        )
        # Create payload indexes for efficient filtering
        for field in ("user_id", "speaker", "session_id", "sample_id", "dia_id", "metadata.speaker"):
            qdrant.create_payload_index(
                collection_name=collection_name,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD,
            )
        qdrant.create_payload_index(
            collection_name=collection_name,
            field_name="content",
            field_schema=PayloadSchemaType.TEXT,
        )
        print(f"Created collection '{collection_name}' with dimension {embedding_dimension}")
    else:
        info = qdrant.get_collection(collection_name)
        existing_dim = getattr(info.config.params.vectors, "size", None)
        if existing_dim is not None and existing_dim != embedding_dimension:
            raise ValueError(
                f"Qdrant collection '{collection_name}' has vector dimension {existing_dim}, "
                f"but configured embedding dimension is {embedding_dimension}. "
                f"The collection must be recreated/re-ingested for the new embedding model rather than mixing vector spaces."
            )
        # Ensure indexes exist even on existing collection
        for field in ("user_id", "speaker", "session_id", "sample_id", "dia_id", "metadata.speaker"):
            qdrant.create_payload_index(
                collection_name=collection_name,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD,
            )
        qdrant.create_payload_index(
            collection_name=collection_name,
            field_name="content",
            field_schema=PayloadSchemaType.TEXT,
        )
        print(f"Collection '{collection_name}' already exists (dimension={existing_dim})")

    total_ingested = 0
    total_skipped = 0

    for conv_idx, conversation_data in enumerate(dataset):
        sample_id = conversation_data["sample_id"]
        user_id = f"locomo_eval_{sample_id.replace('-', '_')}"
        turns = extract_turns(conversation_data["conversation"])

        # Compute point IDs for all turns
        point_ids = [make_point_id(sample_id, t["dia_id"]) for t in turns]

        # Check which already exist in Qdrant
        existing = set()
        try:
            retrieved = qdrant.retrieve(
                collection_name=collection_name,
                ids=point_ids,
                with_payload=False,
                with_vectors=False,
            )
            existing = {str(p.id) for p in retrieved}
        except Exception as e:
            tqdm.write(f"  Warning: could not check existing points: {e}")

        # Filter to new turns only
        new_turns = [(pid, turn) for pid, turn in zip(point_ids, turns, strict=False) if pid not in existing]

        n_skip = len(turns) - len(new_turns)
        total_skipped += n_skip

        if not new_turns:
            print(f"Conversation {conv_idx + 1}/10 ({sample_id}): " f"0 new turns, {n_skip} skipped")
            continue

        # Embed and upsert in batches
        ingested_this_conv = 0
        for batch_start in tqdm(
            range(0, len(new_turns), BATCH_SIZE),
            desc=f"Conv {conv_idx + 1}/10 ({sample_id})",
            unit="batch",
            leave=True,
        ):
            batch = new_turns[batch_start : batch_start + BATCH_SIZE]
            batch_ids = [pid for pid, _ in batch]
            batch_turns = [turn for _, turn in batch]
            if prefix_speaker:
                batch_texts = [f"{turn['speaker']}: {turn['text']}" for turn in batch_turns]
            else:
                batch_texts = [turn["text"] for turn in batch_turns]

            vectors: list[list[float]] | None = None
            for attempt in range(3):
                try:
                    vectors = embed_texts(embedding_service, batch_texts)
                    break
                except Exception as e:
                    if attempt == 2:
                        tqdm.write(f"  ERROR embedding batch after 3 attempts " f"for {sample_id}: {e}")
                        vectors = None
                        break
                    wait = 2**attempt
                    tqdm.write(f"  Retrying batch in {wait}s " f"(attempt {attempt + 1}/3): {e}")
                    time.sleep(wait)

            if vectors is None:
                continue

            points = []
            for pid, vec, turn in zip(batch_ids, vectors, batch_turns, strict=False):
                source_timestamp: str | None = None
                session_datetime = turn.get("session_datetime", "")
                if session_datetime:
                    try:
                        dt = datetime.strptime(session_datetime, "%I:%M %p on %d %B, %Y").replace(tzinfo=UTC)
                        source_timestamp = dt.isoformat()
                    except ValueError:
                        source_timestamp = session_datetime

                content_val = f"{turn['speaker']}: {turn['text']}" if prefix_speaker else turn["text"]
                payload = {
                    "id": pid,
                    "user_id": user_id,
                    "session_id": turn["session_id"],
                    "content": content_val,
                    "source_message_ids": [turn["dia_id"]],
                    "metadata": {
                        "speaker": turn["speaker"],
                        "source_session_id": turn["session_id"],
                        "source_timestamp": source_timestamp,
                        "speaker_a": turn["speaker_a"],
                        "speaker_b": turn["speaker_b"],
                    },
                    "sample_id": sample_id,
                    "conversation_idx": conv_idx,
                    **turn,
                }
                points.append(PointStruct(id=pid, vector=vec, payload=payload))

            try:
                qdrant.upsert(collection_name=collection_name, points=points)
                ingested_this_conv += len(points)
                time.sleep(1)  # avoid overwhelming the connection
            except Exception as e:
                tqdm.write(f"  ERROR upserting batch {batch_start // BATCH_SIZE + 1} " f"for {sample_id}: {e}")
                continue

        total_ingested += ingested_this_conv
        print(f"Conversation {conv_idx + 1}/10 ({sample_id}): " f"{ingested_this_conv} new turns, {n_skip} skipped")

    # Final summary
    print("\n── Summary ────────────────────────────────────────")
    print(f"Total ingested: {total_ingested}")
    print(f"Total skipped:  {total_skipped}")
    print(f"Collection:     {collection_name}")
    qdrant.close()


if __name__ == "__main__":
    main()
