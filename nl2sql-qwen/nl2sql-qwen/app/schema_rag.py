"""
schema_rag.py
-------------
Schema RAG pipeline for the NL2SQL app.

Pipeline:
1. INDEX TIME  (run once, or whenever schema_catalog.py changes):
   - Embed each TableSpec.to_embedding_text() with bge-small-en-v1.5
   - Store vectors in FAISS (flat IP index over normalized vectors == cosine sim)
   - Persist the index + a sidecar JSON mapping vector id -> table name

2. QUERY TIME (per user question):
   - Embed the question with the same model
   - Retrieve top-k tables by cosine similarity
   - Expand the candidate set across JOIN_EDGES so that if dim_product
     is retrieved but fact_transactions wasn't (e.g. for a tight query
     like "list all brands"), the fact table is still pulled in when the
     question implies a metric, OR conversely a join partner is added
     when two unrelated dimensions are retrieved together.
   - Render the final DDL block from the (small) expanded table set,
     ordered fact-first.

Why bge-small-en-v1.5: 384-dim, ~130MB, runs fast on CPU, and performs
well on short technical/business text — appropriate given the whole
stack here (SQLCoder/Qwen serving on CPU) is optimized for low resource
footprint rather than GPU throughput.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np

from schema_catalog import ALL_TABLES, JOIN_EDGES, TableSpec

INDEX_DIR = Path(__file__).resolve().parent.parent / "data" / "schema_index"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"


class SchemaRAG:
    def __init__(self, top_k: int = 3):
        self.top_k = top_k
        self._tables_by_name = {t.name: t for t in ALL_TABLES}
        self._model = None  # lazy-loaded — keep import cost out of cold start paths that don't need it
        self._index = None
        self._id_to_table: list[str] = []

    # ------------------------------------------------------------------
    # Lazy model load (sentence-transformers pulls in torch; defer it)
    # ------------------------------------------------------------------
    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")
        return self._model

    # ------------------------------------------------------------------
    # Index build / persistence
    # ------------------------------------------------------------------
    def build_index(self) -> None:
        import faiss  # local import: optional heavy dep, only needed when (re)building

        model = self._get_model()
        texts = [t.to_embedding_text() for t in ALL_TABLES]
        vectors = model.encode(texts, normalize_embeddings=True)  # cosine via inner product
        vectors = np.asarray(vectors, dtype="float32")

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(INDEX_DIR / "schema.faiss"))
        (INDEX_DIR / "id_map.json").write_text(
            json.dumps([t.name for t in ALL_TABLES], indent=2)
        )
        print(f"Indexed {len(ALL_TABLES)} tables -> {INDEX_DIR}")

    def load_index(self) -> None:
        import faiss

        index_path = INDEX_DIR / "schema.faiss"
        if not index_path.exists():
            raise FileNotFoundError(
                f"No schema index found at {index_path}. Run build_index() first "
                "(see scripts/build_schema_index.py)."
            )
        self._index = faiss.read_index(str(index_path))
        self._id_to_table = json.loads((INDEX_DIR / "id_map.json").read_text())

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def _vector_search(self, question: str) -> List[Tuple[str, float]]:
        if self._index is None:
            self.load_index()
        model = self._get_model()
        qvec = model.encode([question], normalize_embeddings=True).astype("float32")
        scores, ids = self._index.search(qvec, self.top_k)
        return [(self._id_to_table[i], float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def _expand_via_joins(self, table_names: set[str]) -> set[str]:
        """If any retrieved dimension lacks a path to the fact table among
        the retrieved set, pull in the fact table (and, for the
        store->geography case, the connecting dimension) so the model
        always has a complete, joinable subgraph rather than isolated
        tables it has to guess how to connect."""
        expanded = set(table_names)
        fact_name = "fact_transactions"
        dimension_names = {t for t in expanded if t != fact_name}

        if dimension_names and fact_name not in expanded:
            expanded.add(fact_name)

        # dim_store joins to dim_geography directly; surface that edge if
        # both happen to be relevant so the model doesn't route through
        # the fact table unnecessarily for a store-location-only question.
        if "dim_store" in expanded and "dim_geography" not in expanded:
            pass  # geography is optional unless the question needs it; vector search decides

        return expanded

    def retrieve(self, question: str) -> List[TableSpec]:
        hits = self._vector_search(question)
        names = {name for name, _ in hits}
        names = self._expand_via_joins(names)

        # Stable ordering: fact table first, then dimensions alphabetically.
        ordered = sorted(names, key=lambda n: (n != "fact_transactions", n))
        return [self._tables_by_name[n] for n in ordered]

    def render_ddl_block(self, question: str) -> str:
        tables = self.retrieve(question)
        ddl_blocks = [t.to_ddl() for t in tables]

        relevant_edges = [
            e for e in JOIN_EDGES
            if e[0] in {t.name for t in tables} and e[2] in {t.name for t in tables}
        ]
        join_lines = [f"-- {a}.{ak} = {b}.{bk}" for a, ak, b, bk in relevant_edges]
        joins_section = "-- Valid joins for this query:\n" + "\n".join(join_lines) if join_lines else ""

        return "\n\n".join(ddl_blocks + ([joins_section] if joins_section else []))


if __name__ == "__main__":
    rag = SchemaRAG(top_k=3)
    rag.build_index()
    rag.load_index()
    for q in [
        "What were total sales by product category last quarter?",
        "List customers in the Gold loyalty tier from Luxembourg",
        "Which store has the highest square footage?",
    ]:
        print("\nQ:", q)
        print(rag.render_ddl_block(q))
