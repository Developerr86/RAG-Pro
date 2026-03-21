"""Hybrid Keyword RAG implementation using NLP, RRF, and Cross-Encoder re-ranking."""
import os
from typing import List, Dict, Any, Optional, Tuple
import chromadb
from openai import OpenAI
from utils.config import load_env_config
from utils.text_utils import chunk_text


class HybridKeywordRAG:
    """Hybrid Keyword RAG with BoW, RRF, and Cross-Encoder re-ranking."""

    def __init__(self, collection_name: str = "hybrid_rag"):
        """Initialize Hybrid Keyword RAG with NLP features."""
        config = load_env_config()
        self.client = OpenAI(
            base_url=config['OPENAI_API_BASE'],
            api_key=config['OPENAI_API_KEY']
        )
        self.model_id = config['MODEL_ID']

        # Initialize local embedding model
        try:
            from sentence_transformers import SentenceTransformer
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        except Exception as e:
            raise ImportError(
                "Failed to load sentence-transformers. Please install it with: "
                "pip install sentence-transformers"
            ) from e

        # Initialize spaCy for NER and keyword extraction
        try:
            import spacy
            self.nlp = spacy.load('en_core_web_sm')
        except Exception as e:
            raise ImportError(
                "Failed to load spaCy or en_core_web_sm model. "
                "Please install with: pip install spacy && python -m spacy download en_core_web_sm"
            ) from e

        # Initialize BM25
        try:
            from rank_bm25 import BM25Okapi
            self.bm25_class = BM25Okapi
        except Exception as e:
            raise ImportError(
                "Failed to import rank_bm25. Please install with: pip install rank_bm25"
            ) from e

        # Initialize Cross-Encoder for re-ranking
        try:
            from sentence_transformers import CrossEncoder
            self.cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        except Exception as e:
            raise ImportError(
                "Failed to load Cross-Encoder model. Please install with: "
                "pip install sentence-transformers"
            ) from e

        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        # BM25 index (built during indexing, used during retrieval)
        self.bm25_index = None
        self.keyword_docs = []  # Store keyword bags for BM25

    def _extract_features(self, text: str) -> Dict[str, Any]:
        """Extract entities and keywords using spaCy."""
        doc = self.nlp(text)

        # Extract entities (Person, Org, GPE, Product, etc.)
        entities = []
        for ent in doc.ents:
            if ent.text.strip() and ent.label_ in ['PERSON', 'ORG', 'GPE', 'PRODUCT', 'EVENT', 'WORK_OF_ART']:
                entities.append(ent.text.strip().lower().replace(' ', '_'))

        # Extract keywords (nouns and adjectives)
        keywords = []
        for token in doc:
            if token.pos_ in ['NOUN', 'ADJ', 'PROPN'] and not token.is_stop and not token.is_punct:
                lemma = token.lemma_.lower().strip()
                if lemma and len(lemma) > 2:
                    keywords.append(lemma)

        return {
            'entities': list(set(entities)),
            'keywords': list(set(keywords))
        }

    def _create_keyword_bag(self, entities: List[str], keywords: List[str]) -> str:
        """Create space-separated keyword bag string for metadata."""
        return ' '.join(entities + keywords)

    def index_document(self, document_text: str, doc_id: str, chunk_size: int = 1000) -> Dict[str, Any]:
        """Index a document with BoW features in metadata."""
        # Chunk the document
        chunks = chunk_text(document_text, chunk_size=chunk_size, overlap=100)

        # Generate embeddings and prepare for storage
        embeddings = []
        metadatas = []
        ids = []
        keyword_bags = []

        for i, chunk in enumerate(chunks):
            chunk_id = f"{doc_id}_chunk_{i}"
            embedding = self.get_embedding(chunk)

            # Extract features using spaCy
            features = self._extract_features(chunk)
            keyword_bag = self._create_keyword_bag(features['entities'], features['keywords'])

            embeddings.append(embedding)
            metadatas.append({
                "doc_id": doc_id,
                "chunk_index": i,
                "text": chunk,
                "keyword_bag": keyword_bag,
                "entities": ','.join(features['entities']),
                "keywords": ','.join(features['keywords'])
            })
            ids.append(chunk_id)
            keyword_bags.append(keyword_bag.split())

        # Add to ChromaDB
        self.collection.add(
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )

        # Build BM25 index
        self.keyword_docs = keyword_bags
        if len(keyword_bags) > 0:
            self.bm25_index = self.bm25_class(keyword_bags)

        return {
            "document_id": doc_id,
            "chunks_indexed": len(chunks),
            "collection_name": self.collection.name
        }

    def get_embedding(self, text: str) -> List[float]:
        """Get embedding for text using local sentence-transformer model."""
        embedding = self.embedding_model.encode(text, convert_to_tensor=False)
        return embedding.tolist()

    def _semantic_search(self, query: str, top_k: int = 15) -> List[Dict[str, Any]]:
        """Perform semantic similarity search."""
        query_embedding = self.get_embedding(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        retrieved_chunks = []
        if results['ids'] and results['ids'][0]:
            for i in range(len(results['ids'][0])):
                retrieved_chunks.append({
                    "id": results['ids'][0][i],
                    "text": results['metadatas'][0][i]['text'],
                    "distance": results['distances'][0][i] if results['distances'] else None,
                    "metadata": results['metadatas'][0][i]
                })
        return retrieved_chunks

    def _bm25_search(self, query: str, top_k: int = 15) -> List[Dict[str, Any]]:
        """Perform BM25 keyword search."""
        if self.bm25_index is None or len(self.keyword_docs) == 0:
            return []

        # Tokenize query
        tokenized_query = query.lower().split()

        # Get BM25 scores
        bm25_scores = self.bm25_index.get_scores(tokenized_query)

        # Get top-k results
        top_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:top_k]

        # Get metadata for top results
        results = []
        for idx in top_indices:
            if idx < len(self.keyword_docs):
                # Get metadata from ChromaDB
                all_data = self.collection.get(ids=[f"doc_chunk_{idx}"])
                if all_data and all_data['metadatas']:
                    metadata = all_data['metadatas'][0]
                    results.append({
                        "id": f"chunk_{idx}",
                        "text": metadata.get('text', ''),
                        "bm25_score": bm25_scores[idx],
                        "metadata": metadata
                    })

        return results

    def _rrf_merge(self, semantic_results: List[Dict], keyword_results: List[Dict], k: int = 60) -> List[Dict]:
        """Apply Reciprocal Rank Fusion to combine semantic and keyword results."""
        # Create maps for quick lookup
        semantic_map = {r['id']: r for r in semantic_results}
        keyword_map = {r['id']: r for r in keyword_results}

        # Get all unique IDs
        all_ids = set(semantic_map.keys()) | set(keyword_map.keys())

        # Calculate RRF scores
        rrf_scores = []
        for chunk_id in all_ids:
            semantic_rank = None
            keyword_rank = None

            # Find semantic rank
            for i, r in enumerate(semantic_results):
                if r['id'] == chunk_id:
                    semantic_rank = i + 1
                    break

            # Find keyword rank
            for i, r in enumerate(keyword_results):
                if r['id'] == chunk_id:
                    keyword_rank = i + 1
                    break

            # Calculate RRF score
            rrf_score = 0.0
            if semantic_rank is not None:
                rrf_score += 1.0 / (k + semantic_rank)
            if keyword_rank is not None:
                rrf_score += 1.0 / (k + keyword_rank)

            # Get the original data
            data = semantic_map.get(chunk_id) or keyword_map.get(chunk_id)

            rrf_scores.append({
                'id': chunk_id,
                'rrf_score': rrf_score,
                'text': data['text'],
                'metadata': data['metadata'],
                'semantic_rank': semantic_rank,
                'keyword_rank': keyword_rank
            })

        # Sort by RRF score descending
        rrf_scores.sort(key=lambda x: x['rrf_score'], reverse=True)

        return rrf_scores

    def _rerank_with_cross_encoder(self, query: str, candidates: List[Dict]) -> List[Dict]:
        """Re-rank candidates using Cross-Encoder."""
        if not candidates:
            return []

        # Take top 15 candidates for re-ranking
        candidates_to_rerank = candidates[:15]

        # Prepare pairs for cross-encoder
        pairs = [[query, candidate['text']] for candidate in candidates_to_rerank]

        # Get cross-encoder scores
        scores = self.cross_encoder.predict(pairs)

        # Add scores to candidates
        for i, candidate in enumerate(candidates_to_rerank):
            candidate['cross_encoder_score'] = float(scores[i])

        # Sort by cross-encoder score descending
        candidates_to_rerank.sort(key=lambda x: x['cross_encoder_score'], reverse=True)

        return candidates_to_rerank

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Hybrid retrieval with RRF and cross-encoder re-ranking."""
        # Step 1: Semantic search
        semantic_results = self._semantic_search(query, top_k=top_k + 10)

        # Step 2: BM25 keyword search
        keyword_results = self._bm25_search(query, top_k=top_k + 10)

        # Step 3: RRF fusion
        rrf_results = self._rrf_merge(semantic_results, keyword_results)

        # Step 4: Cross-encoder re-ranking
        reranked_results = self._rerank_with_cross_encoder(query, rrf_results)

        # Return top_k results
        return reranked_results[:top_k]

    def generate_answer(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        system_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate answer using retrieved context."""
        # Concatenate context
        context = "\n\n---\n\n".join([chunk['text'] for chunk in context_chunks])

        if system_prompt is None:
            system_prompt = """You are a helpful assistant that answers questions based on the provided context.
Answer the question using only the information from the context. If the context doesn't contain
the answer, say so clearly."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"}
        ]

        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=messages,
            temperature=0.3,
            max_tokens=1500
        )

        return {
            "answer": response.choices[0].message.content,
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
        }

    def query(
        self,
        query: str,
        top_k: int = 5,
        return_context: bool = False
    ) -> Dict[str, Any]:
        """Complete RAG pipeline: retrieve and generate."""
        # Retrieve relevant chunks
        context_chunks = self.retrieve(query, top_k=top_k)

        # Generate answer
        result = self.generate_answer(query, context_chunks)

        if return_context:
            result["context_chunks"] = context_chunks

        return result

    def has_documents(self) -> bool:
        """Check if collection has any documents."""
        try:
            count = self.collection.count()
            return count > 0
        except:
            return False

    def get_document_count(self) -> int:
        """Get number of documents in collection."""
        try:
            return self.collection.count()
        except:
            return 0

    def clear_collection(self):
        """Clear all documents from the collection."""
        self.chroma_client.delete_collection(self.collection.name)
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": "cosine"}
        )
        self.bm25_index = None
        self.keyword_docs = []
