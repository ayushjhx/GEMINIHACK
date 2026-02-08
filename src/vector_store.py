"""
Vector Store for Delby AI
Semantic search over forensic analysis using ChromaDB and Gemini embeddings
"""

# Fix for SQLite version on some systems
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

import os
import json
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import chromadb
from chromadb.config import Settings
import google.generativeai as genai
from google.api_core import exceptions as google_exceptions


class DelbyVectorStore:
    """ChromaDB-based vector store for semantic search over video analysis."""

    def __init__(
        self,
        persist_dir: str = "./chroma_db",
        collection_name: str = "delby_clips",
        api_key: str = None
    ):
        """
        Initialize the vector store.

        Args:
            persist_dir: Directory to persist ChromaDB
            collection_name: Name of the collection
            api_key: Google AI API key for embeddings
        """
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        # Initialize ChromaDB with persistence
        self.client = chromadb.PersistentClient(path=persist_dir)

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Delby AI traffic video forensic analysis"}
        )

        # Initialize Gemini for embeddings
        if api_key:
            genai.configure(api_key=api_key)
        self.embedding_model = "models/gemini-embedding-001"
        self._rate_limit_hit = False

    def _embed_with_retry(self, text: str, task_type: str, max_retries: int = 3) -> Optional[List[float]]:
        """Embed text with retry logic for rate limits."""
        for attempt in range(max_retries):
            try:
                result = genai.embed_content(
                    model=self.embedding_model,
                    content=text,
                    task_type=task_type
                )
                self._rate_limit_hit = False
                return result['embedding']
            except google_exceptions.ResourceExhausted as e:
                self._rate_limit_hit = True
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 15  # 15s, 30s, 45s
                    print(f"Rate limit hit, waiting {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    print(f"Rate limit exceeded after {max_retries} retries")
                    return None
            except Exception as e:
                print(f"Embedding error: {e}")
                return None
        return None

    def get_embedding(self, text: str) -> List[float]:
        """
        Get embedding vector for text using Gemini.

        Args:
            text: Text to embed

        Returns:
            Embedding vector
        """
        return self._embed_with_retry(text, "retrieval_document")

    def get_query_embedding(self, query: str) -> Optional[List[float]]:
        """
        Get embedding vector for a query.

        Args:
            query: Query text

        Returns:
            Embedding vector or None if rate limited
        """
        return self._embed_with_retry(query, "retrieval_query")

    def add_documents(self, search_index_path: str):
        """
        Add documents from search index to vector store.

        Args:
            search_index_path: Path to search index JSON
        """
        with open(search_index_path) as f:
            documents = json.load(f)

        print(f"Adding {len(documents)} documents to vector store...")

        ids = []
        embeddings = []
        metadatas = []
        texts = []

        for i, doc in enumerate(documents):
            clip_id = doc["clip_id"]
            text = doc["text"]

            # Generate embedding
            try:
                embedding = self.get_embedding(text)
            except Exception as e:
                print(f"Error embedding {clip_id}: {e}")
                continue

            ids.append(clip_id)
            embeddings.append(embedding)
            texts.append(text)

            # Store metadata (ChromaDB requires simple types)
            metadata = {
                "video_path": doc["video_path"],
                "start_time": doc["start_time"],
                "end_time": doc["end_time"],
                "summary": doc.get("summary", "")[:500],  # Truncate for metadata
                "safety_score": doc.get("safety_score", 5),
                "full_analysis_json": json.dumps(doc.get("full_analysis", {}))
            }
            metadatas.append(metadata)

            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(documents)} documents")

        # Add to collection in batch
        if ids:
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=texts
            )
            print(f"Added {len(ids)} documents to collection")

    def search(
        self,
        query: str,
        n_results: int = 5,
        min_safety_score: int = None,
        max_safety_score: int = None
    ) -> List[Dict]:
        """
        Search for relevant clips.

        Args:
            query: Natural language query
            n_results: Number of results to return
            min_safety_score: Filter by minimum safety score
            max_safety_score: Filter by maximum safety score

        Returns:
            List of matching documents with scores
        """
        # Get query embedding
        query_embedding = self.get_query_embedding(query)

        # If rate limited, fall back to keyword search
        if query_embedding is None:
            print("Rate limited - using keyword fallback search")
            return self._keyword_search(query, n_results)

        # Build where filter
        where_filter = None
        if min_safety_score is not None or max_safety_score is not None:
            conditions = []
            if min_safety_score is not None:
                conditions.append({"safety_score": {"$gte": min_safety_score}})
            if max_safety_score is not None:
                conditions.append({"safety_score": {"$lte": max_safety_score}})

            if len(conditions) == 1:
                where_filter = conditions[0]
            else:
                where_filter = {"$and": conditions}

        # Query collection
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )

        # Format results
        formatted = []
        for i in range(len(results["ids"][0])):
            metadata = results["metadatas"][0][i]

            # Parse full analysis if available
            full_analysis = {}
            if "full_analysis_json" in metadata:
                try:
                    full_analysis = json.loads(metadata["full_analysis_json"])
                except json.JSONDecodeError:
                    pass

            formatted.append({
                "clip_id": results["ids"][0][i],
                "score": 1 - results["distances"][0][i],  # Convert distance to similarity
                "text": results["documents"][0][i],
                "video_path": metadata["video_path"],
                "start_time": metadata["start_time"],
                "end_time": metadata["end_time"],
                "summary": metadata["summary"],
                "safety_score": metadata["safety_score"],
                "full_analysis": full_analysis
            })

        return formatted

    def _keyword_search(self, query: str, n_results: int = 5) -> List[Dict]:
        """
        Fallback keyword-based search when embeddings are rate limited.
        Uses ChromaDB's where_document filter for text matching.
        """
        # Get all documents and do simple text matching
        try:
            all_docs = self.collection.get(
                include=["documents", "metadatas"]
            )

            if not all_docs["ids"]:
                return []

            # Simple keyword matching
            query_lower = query.lower()
            query_words = set(query_lower.split())

            scored_results = []
            for i, doc_id in enumerate(all_docs["ids"]):
                doc_text = all_docs["documents"][i].lower() if all_docs["documents"][i] else ""
                metadata = all_docs["metadatas"][i]

                # Count keyword matches
                matches = sum(1 for word in query_words if word in doc_text)
                if matches > 0:
                    # Parse full analysis if available
                    full_analysis = {}
                    if "full_analysis_json" in metadata:
                        try:
                            full_analysis = json.loads(metadata["full_analysis_json"])
                        except json.JSONDecodeError:
                            pass

                    scored_results.append({
                        "clip_id": doc_id,
                        "score": matches / len(query_words),
                        "text": all_docs["documents"][i],
                        "video_path": metadata.get("video_path", ""),
                        "start_time": metadata.get("start_time", 0),
                        "end_time": metadata.get("end_time", 0),
                        "summary": metadata.get("summary", ""),
                        "safety_score": metadata.get("safety_score", 5),
                        "full_analysis": full_analysis,
                        "_fallback": True  # Mark as fallback result
                    })

            # Sort by score and return top n
            scored_results.sort(key=lambda x: x["score"], reverse=True)
            return scored_results[:n_results]

        except Exception as e:
            print(f"Keyword search error: {e}")
            return []

    def get_stats(self) -> Dict:
        """Get collection statistics."""
        return {
            "collection_name": self.collection_name,
            "document_count": self.collection.count(),
            "persist_dir": self.persist_dir
        }


class ReRanker:
    """Re-rank search results using Gemini for more accurate matching."""

    def __init__(self, api_key: str):
        """
        Initialize re-ranker.

        Args:
            api_key: Google AI API key
        """
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("gemini-3-flash-preview")

    def rerank(
        self,
        query: str,
        results: List[Dict],
        top_k: int = 3
    ) -> Tuple[List[Dict], str]:
        """
        Re-rank results using Gemini.

        Args:
            query: Original user query
            results: Search results to re-rank
            top_k: Number of top results to consider

        Returns:
            Tuple of (re-ranked results, explanation)
        """
        if not results:
            return [], "No results to re-rank"

        # Prepare context for Gemini
        candidates = []
        for i, r in enumerate(results[:top_k]):
            candidates.append({
                "index": i,
                "clip_id": r["clip_id"],
                "summary": r["summary"],
                "text": r["text"][:500]  # Truncate for context
            })

        prompt = f"""The user asked: "{query}"

Here are {len(candidates)} candidate video clips found by semantic search:

{json.dumps(candidates, indent=2)}

Based on the user's query, rank these candidates from most to least relevant.
Also explain which clip best answers the user's question and why.

Output JSON:
{{
    "ranking": [list of indices from most to least relevant],
    "best_match_index": index of best match,
    "explanation": "Why the best match answers the query",
    "relevance_scores": [score 0-1 for each candidate]
}}
"""

        try:
            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.1,
                    response_mime_type="application/json"
                )
            )
        except google_exceptions.ResourceExhausted:
            # Rate limited - return original order
            return results[:top_k], "Re-ranking skipped (rate limit)"
        except Exception as e:
            return results[:top_k], f"Re-ranking skipped ({str(e)})"

        try:
            rerank_result = json.loads(response.text)
        except json.JSONDecodeError:
            # Fallback to original order
            return results[:top_k], "Could not re-rank results"

        # Reorder results
        ranking = rerank_result.get("ranking", list(range(len(candidates))))
        reranked = []
        for idx in ranking:
            if 0 <= idx < len(results):
                result = results[idx].copy()
                # Add relevance score if available
                scores = rerank_result.get("relevance_scores", [])
                if idx < len(scores):
                    result["relevance_score"] = scores[ranking.index(idx)]
                reranked.append(result)

        explanation = rerank_result.get("explanation", "")

        return reranked, explanation


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Vector store operations")
    parser.add_argument("--api_key", required=True, help="Google AI API key")
    parser.add_argument("--action", choices=["index", "search", "stats"], required=True)
    parser.add_argument("--index_path", help="Path to search index JSON (for indexing)")
    parser.add_argument("--query", help="Search query")
    parser.add_argument("--persist_dir", default="./chroma_db", help="ChromaDB persist directory")

    args = parser.parse_args()

    store = DelbyVectorStore(
        persist_dir=args.persist_dir,
        api_key=args.api_key
    )

    if args.action == "index":
        if not args.index_path:
            print("Error: --index_path required for indexing")
        else:
            store.add_documents(args.index_path)

    elif args.action == "search":
        if not args.query:
            print("Error: --query required for search")
        else:
            results = store.search(args.query)
            print(f"\nSearch results for: '{args.query}'\n")
            for i, r in enumerate(results):
                print(f"{i+1}. [{r['clip_id']}] (score: {r['score']:.3f})")
                print(f"   {r['summary']}")
                print(f"   Video: {r['video_path']}")
                print()

    elif args.action == "stats":
        stats = store.get_stats()
        print(f"Collection: {stats['collection_name']}")
        print(f"Documents: {stats['document_count']}")
        print(f"Persist dir: {stats['persist_dir']}")
