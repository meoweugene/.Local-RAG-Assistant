import sqlite3
import numpy as np
import os

class HybridSearchEngine:
    """
    Manages SQLite database storage for documents and text chunks.
    Implements hybrid search using Sparse BM25 (SQLite FTS5) and Dense Vector search,
    combining them with Reciprocal Rank Fusion (RRF).
    """
    def __init__(self, db_path: str = "rag_storage.db"):
        self.db_path = db_path
        self._init_db()

    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self):
        with self._get_connection() as conn:
            # Create Documents table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_name TEXT UNIQUE NOT NULL,
                    upload_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            
            # Create Chunks table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
                );
            """)
            
            # Create FTS5 table for keyword matching
            conn.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS document_chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    content
                );
            """)
            conn.commit()

    def add_document(self, file_name: str, chunks: list[str], embeddings: np.ndarray) -> int:
        """
        Inserts a document, its chunks, and their embeddings into the database.
        Returns the inserted document ID.
        """
        with self._get_connection() as conn:
            try:
                # Insert document record
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO documents (file_name) VALUES (?)",
                    (file_name,)
                )
                doc_id = cursor.lastrowid
                
                # Insert chunks and build FTS index
                for idx, (content, embedding) in enumerate(zip(chunks, embeddings)):
                    # Store vector embedding as binary blob
                    emb_blob = embedding.tobytes()
                    cursor.execute(
                        """
                        INSERT INTO document_chunks (document_id, chunk_index, content, embedding)
                        VALUES (?, ?, ?, ?)
                        """,
                        (doc_id, idx, content, emb_blob)
                    )
                    chunk_id = cursor.lastrowid
                    
                    # Store in FTS virtual table
                    cursor.execute(
                        "INSERT INTO document_chunks_fts (chunk_id, content) VALUES (?, ?)",
                        (chunk_id, content)
                    )
                
                conn.commit()
                return doc_id
            except sqlite3.IntegrityError:
                # Document already exists, delete old one and re-add
                self.delete_document_by_name(file_name)
                return self.add_document(file_name, chunks, embeddings)

    def delete_document_by_name(self, file_name: str):
        """
        Deletes a document and all its associated chunks (including FTS entries).
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # Find doc ID
            cursor.execute("SELECT id FROM documents WHERE file_name = ?", (file_name,))
            row = cursor.fetchone()
            if row:
                doc_id = row["id"]
                # Get chunk IDs to clean FTS table
                cursor.execute("SELECT id FROM document_chunks WHERE document_id = ?", (doc_id,))
                chunk_ids = [r["id"] for r in cursor.fetchall()]
                
                # Delete from FTS5
                if chunk_ids:
                    placeholders = ",".join("?" for _ in chunk_ids)
                    cursor.execute(
                        f"DELETE FROM document_chunks_fts WHERE chunk_id IN ({placeholders})",
                        chunk_ids
                    )
                
                # Delete from documents table (cascades to document_chunks)
                cursor.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
                conn.commit()

    def list_documents(self) -> list[dict]:
        """
        Lists all documents stored in the database.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id, file_name, upload_time FROM documents ORDER BY upload_time DESC")
            return [dict(row) for row in cursor.fetchall()]

    def get_document_stats(self) -> dict:
        """
        Returns stats about documents and total chunks.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) as count FROM documents")
            doc_count = cursor.fetchone()["count"]
            cursor.execute("SELECT COUNT(*) as count FROM document_chunks")
            chunk_count = cursor.fetchone()["count"]
            return {"doc_count": doc_count, "chunk_count": chunk_count}

    def clear_database(self):
        """
        Clears all tables in the database.
        """
        with self._get_connection() as conn:
            conn.execute("DELETE FROM documents")
            conn.execute("DELETE FROM document_chunks_fts")
            conn.commit()

    def _dense_search(self, query_embedding: np.ndarray, top_k: int = 20) -> list[tuple[int, float]]:
        """
        Runs dense vector cosine similarity using numpy.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id, embedding FROM document_chunks")
            rows = cursor.fetchall()
            
            if not rows:
                return []
                
            chunk_ids = []
            db_embeddings = []
            
            for row in rows:
                chunk_ids.append(row["id"])
                # Read embedding back from bytes
                emb = np.frombuffer(row["embedding"], dtype=np.float32)
                db_embeddings.append(emb)
                
            db_embeddings = np.array(db_embeddings, dtype=np.float32)
            
            # Since stored embeddings and query embeddings are already L2 normalized,
            # Cosine similarity is exactly the dot product!
            scores = np.dot(db_embeddings, query_embedding)
            
            # Zip and sort by score descending
            results = list(zip(chunk_ids, scores))
            results.sort(key=lambda x: x[1], reverse=True)
            
            return results[:top_k]

    def _sparse_search(self, query_text: str, top_k: int = 20) -> list[tuple[int, float]]:
        """
        Runs sparse text keyword matching using SQLite FTS5 BM25 ranking.
        """
        # Sanitize query by cleaning special characters that cause FTS syntax errors
        sanitized_query = "".join([c if c.isalnum() or c.isspace() else " " for c in query_text]).strip()
        if not sanitized_query:
            return []
            
        # Format for FTS MATCH: join words with OR or just pass standard string
        # FTS5 matches tokens automatically. We query it.
        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                # -bm25() returns positive values (higher is better match)
                cursor.execute(
                    """
                    SELECT chunk_id, -bm25(document_chunks_fts) as score
                    FROM document_chunks_fts
                    WHERE document_chunks_fts MATCH ?
                    ORDER BY score DESC
                    LIMIT ?
                    """,
                    (sanitized_query, top_k)
                )
                return [(int(row["chunk_id"]), float(row["score"])) for row in cursor.fetchall()]
            except sqlite3.OperationalError:
                # Fallback to simple LIKE search if MATCH syntax errors out
                cursor.execute(
                    """
                    SELECT c.id as chunk_id, 1.0 as score
                    FROM document_chunks c
                    WHERE c.content LIKE ?
                    LIMIT ?
                    """,
                    (f"%{query_text}%", top_k)
                )
                return [(int(row["chunk_id"]), float(row["score"])) for row in cursor.fetchall()]

    def hybrid_search(self, query_text: str, query_embedding: np.ndarray, alpha: float = 0.5, top_n: int = 5) -> list[dict]:
        """
        Performs Hybrid Search using RRF (Reciprocal Rank Fusion) to combine Dense and Sparse rankings.
        - alpha: Weight given to Dense vs Sparse search (for final ranking display)
        - top_n: Number of final document chunks to return
        """
        # Run independent searches
        dense_results = self._dense_search(query_embedding, top_k=50)
        sparse_results = self._sparse_search(query_text, top_k=50)
        
        # Calculate RRF Scores
        # RRF_Score = Sum( 1 / (60 + Rank) )
        rrf_scores = {}
        dense_ranks = {chunk_id: rank for rank, (chunk_id, _) in enumerate(dense_results, start=1)}
        sparse_ranks = {chunk_id: rank for rank, (chunk_id, _) in enumerate(sparse_results, start=1)}
        
        all_chunk_ids = set(dense_ranks.keys()).union(set(sparse_ranks.keys()))
        
        for chunk_id in all_chunk_ids:
            dense_rank = dense_ranks.get(chunk_id, None)
            sparse_rank = sparse_ranks.get(chunk_id, None)
            
            score = 0.0
            if dense_rank is not None:
                score += 1.0 / (60.0 + dense_rank)
            if sparse_rank is not None:
                score += 1.0 / (60.0 + sparse_rank)
                
            rrf_scores[chunk_id] = score
            
        # Sort chunks by RRF Score
        sorted_chunks = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        
        if not sorted_chunks:
            return []
            
        # Fetch chunk details from DB
        retrieved_chunks = []
        with self._get_connection() as conn:
            cursor = conn.cursor()
            for chunk_id, rrf_score in sorted_chunks:
                cursor.execute(
                    """
                    SELECT c.content, c.chunk_index, d.file_name
                    FROM document_chunks c
                    JOIN documents d ON c.document_id = d.id
                    WHERE c.id = ?
                    """,
                    (chunk_id,)
                )
                row = cursor.fetchone()
                if row:
                    # Determine source search methods
                    source_dense = chunk_id in dense_ranks
                    source_sparse = chunk_id in sparse_ranks
                    search_source = "Hybrid (Dense + Sparse)" if (source_dense and source_sparse) else \
                                    ("Dense (Vector)" if source_dense else "Sparse (Keyword)")
                                    
                    retrieved_chunks.append({
                        "chunk_id": chunk_id,
                        "file_name": row["file_name"],
                        "chunk_index": row["chunk_index"],
                        "content": row["content"],
                        "rrf_score": rrf_score,
                        "source": search_source
                    })
                    
        return retrieved_chunks
