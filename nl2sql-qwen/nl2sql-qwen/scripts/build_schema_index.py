"""
build_schema_index.py
----------------------
Run once after defining/changing app/schema_catalog.py to (re)build the
FAISS index used by Schema RAG at query time.

    python scripts/build_schema_index.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from schema_rag import SchemaRAG  # noqa: E402

if __name__ == "__main__":
    rag = SchemaRAG()
    rag.build_index()
