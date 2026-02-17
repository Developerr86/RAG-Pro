"""Traditional RAG implementation using ChromaDB vector store with local embeddings."""
import os
import hashlib
from typing import List, Dict, Any, Optional
import chromadb
from openai import OpenAI
from utils.config import load_env_config
from utils.text_utils import chunk_text


class TraditionalRAG:
    """Traditional RAG with ChromaDB vector store using local embeddings."""
    
    def __init__(self, collection_name: str = "traditional_rag"):
        """Initialize Traditional RAG with ChromaDB and local embeddings."""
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
        
        # Initialize ChromaDB (new API)
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        
        # Get or create collection
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def get_embedding(self, text: str) -> List[float]:
        """Get embedding for text using local sentence-transformer model."""
        # Generate embedding locally
        embedding = self.embedding_model.encode(text, convert_to_tensor=False)
        return embedding.tolist()
    
    def index_document(self, document_text: str, doc_id: str, chunk_size: int = 1000) -> Dict[str, Any]:
        """Index a document by chunking and storing embeddings."""
        # Chunk the document
        chunks = chunk_text(document_text, chunk_size=chunk_size, overlap=100)
        
        # Generate embeddings and prepare for storage
        embeddings = []
        metadatas = []
        ids = []
        
        for i, chunk in enumerate(chunks):
            chunk_id = f"{doc_id}_chunk_{i}"
            embedding = self.get_embedding(chunk)
            
            embeddings.append(embedding)
            metadatas.append({
                "doc_id": doc_id,
                "chunk_index": i,
                "text": chunk
            })
            ids.append(chunk_id)
        
        # Add to ChromaDB
        self.collection.add(
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        
        return {
            "document_id": doc_id,
            "chunks_indexed": len(chunks),
            "collection_name": self.collection.name
        }
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Retrieve top-k relevant chunks for a query."""
        query_embedding = self.get_embedding(query)
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        retrieved_chunks = []
        for i in range(len(results['ids'][0])):
            retrieved_chunks.append({
                "id": results['ids'][0][i],
                "text": results['metadatas'][0][i]['text'],
                "distance": results['distances'][0][i] if results['distances'] else None,
                "metadata": results['metadatas'][0][i]
            })
        
        return retrieved_chunks
    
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
