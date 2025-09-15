#!/usr/bin/env python3
"""
peek_chroma.py — quick peek into a ChromaDB collection.

Usage:
  python peek_chroma.py \
      --path ./chromaDB \
      --collection real_docs \
      --n 5 \
      [--show-embeddings]

Notes:
- Only reads an existing ChromaDB; it will NOT create collections.
- Prints a sample (peek) of stored items with metadata and a text snippet.
"""
from __future__ import annotations
import argparse
import sys
import textwrap
from typing import List, Dict, Any

import chromadb
from chromadb.config import Settings


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Peek into a ChromaDB collection")
    ap.add_argument("--path", default="./chromaDB", help="Path to Chroma persistence dir")
    ap.add_argument("--collection", default="real_docs", help="Collection name to inspect")
    ap.add_argument("--n", type=int, default=5, help="How many items to show")
    ap.add_argument("--show-embeddings", action="store_true",
                    help="Print embedding length for each item (not full vectors)")
    return ap.parse_args()


def list_collections(client: chromadb.ClientAPI) -> List[str]:
    names = []
    try:
        cols = client.list_collections()
        for c in cols:
            names.append(getattr(c, "name", c.get("name")))  # support both object/dict forms
    except Exception:
        pass
    return names


def open_collection(client: chromadb.ClientAPI, name: str):
    try:
        return client.get_collection(name)
    except Exception as e:
        raise RuntimeError(f"Collection '{name}' not found. Available: {list_collections(client)}") from e


def snippet(text: str, width: int = 100) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= width else text[: width - 1] + "…"


def normalize_result(result: Dict[str, Any], n: int) -> Dict[str, List[Any]]:
    """Ensure we have parallel lists: ids, documents, metadatas, embeddings (optional)."""
    ids = result.get("ids") or []
    docs = result.get("documents") or []
    metas = result.get("metadatas") or []
    embs = result.get("embeddings") or []

    # Some APIs return nested lists (e.g., [[...]]); flatten one level if so
    if ids and isinstance(ids[0], list): ids = ids[0]
    if docs and isinstance(docs[0], list): docs = docs[0]
    if metas and isinstance(metas[0], list): metas = metas[0]
    if embs and isinstance(embs[0], list) and embs and isinstance(embs[0][0], (float, int)) is False:
        # embeddings shape can be [[vecs...]]; collapse one level if needed
        embs = embs[0]

    # Truncate to n
    return {
        "ids": ids[:n],
        "documents": docs[:n],
        "metadatas": metas[:n],
        "embeddings": embs[:n] if embs else []
    }


def main():
    args = parse_args()

    client = chromadb.PersistentClient(
        path=args.path,
        settings=Settings(anonymized_telemetry=False),
    )

    all_names = list_collections(client)
    print(f"Chroma path: {args.path}")
    print(f"Collections: {all_names or '— none —'}")

    try:
        coll = open_collection(client, args.collection)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        sys.exit(1)

    # Count
    try:
        total = coll.count()
    except Exception:
        total = None
    print(f"\nTarget collection: {args.collection}")
    print(f"Total items: {total if total is not None else 'unknown'}")

    # Try peek with limit, then peek() only, then get(limit=...)
    peek_res = None
    try:
        peek_res = coll.peek(limit=args.n)  # works on many versions
    except TypeError:
        try:
            raw = coll.peek()               # no-arg version
            if isinstance(raw, dict):
                peek_res = normalize_result(raw, args.n)
            elif isinstance(raw, list):
                # Some legacy returns list of dicts; adapt minimally
                ids = [d.get("id", "") for d in raw[:args.n]]
                docs = [d.get("document", "") for d in raw[:args.n]]
                metas = [d.get("metadata", {}) for d in raw[:args.n]]
                peek_res = {"ids": ids, "documents": docs, "metadatas": metas, "embeddings": []}
        except Exception:
            peek_res = None
    except Exception:
        peek_res = None

    if not peek_res:
        # Fallback to get()
        try:
            include = ["documents", "metadatas"]
            if args.show_embeddings:
                include.append("embeddings")
            got = coll.get(limit=args.n, include=include)
            peek_res = normalize_result(got, args.n)
        except Exception as e:
            print(f"Failed to fetch sample items (peek/get): {e}", file=sys.stderr)
            sys.exit(2)

    ids = peek_res.get("ids", [])
    docs = peek_res.get("documents", [])
    metas = peek_res.get("metadatas", [])
    embs = peek_res.get("embeddings", [])

    if not ids:
        print("\nNo items to show (collection empty?).")
        sys.exit(0)

    # Print sample
    print("\nSample items:")
    for i, _id in enumerate(ids):
        meta = metas[i] if i < len(metas) else {}
        doc = docs[i] if i < len(docs) else ""
        emb_dim = len(embs[i]) if (args.show_embeddings and i < len(embs) and embs[i] is not None) else None

        title = meta.get("title") or meta.get("source") or ""
        ftype = meta.get("filetype", "")
        src = meta.get("source_path", meta.get("source", ""))
        last = meta.get("last_modified", "")
        chunk_idx = meta.get("chunk_index", "")

        print("\n" + "=" * 80)
        print(f"[{i+1}] id={_id}" + (f" | emb_dim={emb_dim}" if emb_dim is not None else ""))
        if title:
            print(f"     title: {title}")
        if ftype:
            print(f"   filetype: {ftype}")
        if src:
            print(f"     source: {src}")
        if last:
            print(f"last_modified: {last}")
        if chunk_idx != "":
            print(f" chunk_index: {chunk_idx}")
        print("- document snippet -")
        print(textwrap.fill(snippet(doc, 400), width=100))

    print("\nDone.")


if __name__ == "__main__":
    main()
