

# ── Disable TensorFlow (we only use PyTorch) to avoid Keras 3 compat errors ──
import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import json
import sys
import time
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = PROJECT_ROOT / "artifact" / "redrob_embedding_chunks.json"
OUTPUT_DIR = PROJECT_ROOT / "artifact"

CHUNK_EMB_PATH = OUTPUT_DIR / "jd_chunk_embeddings.npy"
QUERY_EMB_PATH = OUTPUT_DIR / "jd_query_embedding.npy"
CHUNK_META_PATH = OUTPUT_DIR / "jd_chunk_metadata.json"


MODEL_NAME = "BAAI/bge-base-en-v1.5"
EMBEDDING_DIM = 768

BGE_QUERY_PREFIX = "Represent this sentence: "

SECTION_WEIGHTS = {
    "must_have": 3.0,
    "disqualifiers": 2.5,
    "ideal_candidate": 2.0,
    "nice_to_have": 1.5,
    "overview": 1.3,
    "experience_band": 1.5,
    "first_90_days": 0.9,
    "culture": 1.0,
    "preamble": 0.5,
    "location_logistics": 0.7,
}


def load_chunks(path: Path) -> list[dict]:
    """Load the JD embedding chunks JSON."""
    with open(path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"[INFO] Loaded {len(chunks)} JD chunks from {path.name}")
    return chunks


def load_model(model_name: str):
    """Load the SentenceTransformer model."""
    from sentence_transformers import SentenceTransformer

    print(f"[INFO] Loading model: {model_name} ...")
    t0 = time.time()
    model = SentenceTransformer(model_name)
    print(f"[INFO] Model loaded in {time.time() - t0:.1f}s  "
          f"(dim={model.get_sentence_embedding_dimension()})")
    return model


def encode_chunks(model, chunks: list[dict]) -> np.ndarray:
    """
    Encode each chunk's text with the BGE query prefix.
    Returns an (N, 768) float32 matrix, L2-normalised.
    """
    texts = [BGE_QUERY_PREFIX + chunk["text"] for chunk in chunks]
    print(f"[INFO] Encoding {len(texts)} chunks ...")
    t0 = time.time()
    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        normalize_embeddings=True,   # L2-normalise for cosine similarity
    )
    elapsed = time.time() - t0
    print(f"[INFO] Encoding complete in {elapsed:.1f}s  "
          f"-> shape {embeddings.shape}")
    return embeddings.astype(np.float32)


def build_composite_query(
    embeddings: np.ndarray,
    chunks: list[dict],
    weights: dict[str, float],
) -> np.ndarray:
    """
    Build a single weighted-average JD query vector.
    Sections not in the weights dict default to 1.0.
    Result is L2-normalised → shape (1, 768).
    """
    w = np.array(
        [weights.get(c["section"], 1.0) for c in chunks],
        dtype=np.float32,
    )
    # weighted average
    composite = (embeddings * w[:, None]).sum(axis=0) / w.sum()
    # L2-normalise
    composite = composite / np.linalg.norm(composite)
    return composite.reshape(1, -1)


def save_outputs(
    chunk_embeddings: np.ndarray,
    query_embedding: np.ndarray,
    chunks: list[dict],
    weights: dict[str, float],
) -> None:
    """Persist embeddings and metadata to disk."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    np.save(CHUNK_EMB_PATH, chunk_embeddings)
    print(f"[SAVE] {CHUNK_EMB_PATH.name}  -> {chunk_embeddings.shape}")

    np.save(QUERY_EMB_PATH, query_embedding)
    print(f"[SAVE] {QUERY_EMB_PATH.name} -> {query_embedding.shape}")

    # Metadata: chunk_id -> index mapping + weights used
    meta = {
        "model": MODEL_NAME,
        "embedding_dim": EMBEDDING_DIM,
        "num_chunks": len(chunks),
        "section_weights": weights,
        "chunks": [
            {
                "index": i,
                "chunk_id": c["chunk_id"],
                "section": c["section"],
                "title": c["title"],
                "weight": weights.get(c["section"], 1.0),
                "text_length": len(c["text"]),
            }
            for i, c in enumerate(chunks)
        ],
    }
    with open(CHUNK_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[SAVE] {CHUNK_META_PATH.name}")


def main():
    print("=" * 60)
    print(" Layer 1 - JD Embedding Generation")
    print(f" Model : {MODEL_NAME}")
    print("=" * 60)

    # 1. Load chunks
    chunks = load_chunks(CHUNKS_PATH)

    # 2. Load model
    model = load_model(MODEL_NAME)

    # 3. Encode each chunk
    chunk_embeddings = encode_chunks(model, chunks)
    assert chunk_embeddings.shape == (len(chunks), EMBEDDING_DIM), \
        f"Unexpected shape: {chunk_embeddings.shape}"

    # 4. Build composite query vector
    query_embedding = build_composite_query(
        chunk_embeddings, chunks, SECTION_WEIGHTS
    )

    # 5. Save everything
    save_outputs(chunk_embeddings, query_embedding, chunks, SECTION_WEIGHTS)

    print()
    print("[OK] JD embeddings ready. Next step -> Layer 2 (candidate embeddings)")
    print(f"  Composite query vector: {QUERY_EMB_PATH}")
    print(f"  Per-chunk embeddings:   {CHUNK_EMB_PATH}")


if __name__ == "__main__":
    main()
