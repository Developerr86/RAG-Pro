"""Agentic RAG implementation with LLM-driven search strategy using local embeddings."""
import json
from typing import List, Dict, Any, Optional
import chromadb
from openai import OpenAI
from utils.config import load_env_config
from utils.text_utils import chunk_text


class AgenticRAG:
    """Agentic RAG where LLM controls the retrieval process using local embeddings."""
    
    def __init__(self, collection_name: str = "agentic_rag"):
        """Initialize Agentic RAG with local embeddings."""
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
        
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        self.reasoning_trace: List[Dict[str, Any]] = []
    
    def get_embedding(self, text: str) -> List[float]:
        """Get embedding for text using local sentence-transformer model."""
        # Generate embedding locally
        embedding = self.embedding_model.encode(text, convert_to_tensor=False)
        return embedding.tolist()
    
    def index_document(self, document_text: str, doc_id: str, chunk_size: int = 1000) -> Dict[str, Any]:
        """Index a document into the vector store."""
        chunks = chunk_text(document_text, chunk_size=chunk_size, overlap=100)
        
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
    
    def similarity_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Perform similarity search."""
        query_embedding = self.get_embedding(query)
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        chunks = []
        for i in range(len(results['ids'][0])):
            chunks.append({
                "id": results['ids'][0][i],
                "text": results['metadatas'][0][i]['text'],
                "distance": results['distances'][0][i] if results['distances'] else None,
                "metadata": results['metadatas'][0][i]
            })
        
        return chunks
    
    def get_neighbors(self, chunk_id: str, window: int = 2) -> List[Dict[str, Any]]:
        """Get neighboring chunks for additional context."""
        # Extract doc_id and chunk_index from chunk_id
        parts = chunk_id.rsplit('_chunk_', 1)
        if len(parts) != 2:
            return []
        
        doc_id, chunk_idx = parts[0], int(parts[1])
        
        # Get chunks in the neighborhood
        neighbor_ids = []
        for i in range(max(0, chunk_idx - window), chunk_idx + window + 1):
            neighbor_ids.append(f"{doc_id}_chunk_{i}")
        
        try:
            results = self.collection.get(ids=neighbor_ids)
            neighbors = []
            for i, id in enumerate(results['ids']):
                neighbors.append({
                    "id": id,
                    "text": results['metadatas'][i]['text'],
                    "metadata": results['metadatas'][i]
                })
            return neighbors
        except:
            return []
    
    def agent_reasoning_step(
        self, 
        query: str, 
        current_context: List[Dict[str, Any]],
        step_number: int,
        max_steps: int = 5
    ) -> Dict[str, Any]:
        """Single reasoning step where agent decides next action."""
        
        system_prompt = f"""You are an intelligent document retrieval agent. Your task is to find the most relevant 
information to answer a user's question. You have access to a document collection that has been chunked and embedded.

Current step: {step_number}/{max_steps}

You can perform the following actions:
1. "search" - Perform a similarity search with a specific query
2. "expand" - Get neighboring chunks around a specific chunk for more context
3. "answer" - If you have sufficient information to answer the question

Respond in JSON format:
{{
    "action": "search|expand|answer",
    "reasoning": "Your reasoning for this action",
    "search_query": "If action is search, the query to use",
    "target_chunk": "If action is expand, the chunk ID to expand around",
    "relevance_assessment": "Assessment of current context relevance (high/medium/low)",
    "confidence": 0.0-1.0
}}"""

        # Build context string
        context_str = ""
        if current_context:
            context_str = "\n\n".join([
                f"Chunk {i+1} (ID: {chunk['id']}):\n{chunk['text'][:300]}..."
                for i, chunk in enumerate(current_context[-5:])  # Last 5 chunks
            ])
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"""User Question: {query}

Current Retrieved Context:
{context_str if context_str else "No context retrieved yet."}

What action should you take next?"""}
        ]
        
        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=messages,
            temperature=0.2,
            max_tokens=800,
            response_format={"type": "json_object"}
        )
        
        result = json.loads(response.choices[0].message.content)
        result["tokens_used"] = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens
        }
        
        return result
    
    def query(
        self, 
        query: str, 
        max_steps: int = 5,
        initial_top_k: int = 3
    ) -> Dict[str, Any]:
        """Agentic RAG query with reasoning loop."""
        self.reasoning_trace = []
        all_context = []
        total_tokens = {"prompt_tokens": 0, "completion_tokens": 0}
        
        # Initial search
        step = 1
        initial_chunks = self.similarity_search(query, top_k=initial_top_k)
        all_context.extend(initial_chunks)
        
        self.reasoning_trace.append({
            "step": step,
            "action": "initial_search",
            "reasoning": "Starting with similarity search",
            "chunks_found": len(initial_chunks),
            "chunk_ids": [c['id'] for c in initial_chunks]
        })
        
        # Agent reasoning loop
        for step in range(2, max_steps + 1):
            # Get agent's decision
            decision = self.agent_reasoning_step(
                query, all_context, step, max_steps
            )
            
            total_tokens["prompt_tokens"] += decision["tokens_used"]["prompt_tokens"]
            total_tokens["completion_tokens"] += decision["tokens_used"]["completion_tokens"]
            
            trace_entry = {
                "step": step,
                "action": decision["action"],
                "reasoning": decision["reasoning"],
                "relevance_assessment": decision.get("relevance_assessment", "unknown"),
                "confidence": decision.get("confidence", 0.0)
            }
            
            if decision["action"] == "answer":
                self.reasoning_trace.append(trace_entry)
                break
            
            elif decision["action"] == "search":
                search_query = decision.get("search_query", query)
                new_chunks = self.similarity_search(search_query, top_k=3)
                all_context.extend(new_chunks)
                trace_entry["search_query"] = search_query
                trace_entry["chunks_found"] = len(new_chunks)
                trace_entry["chunk_ids"] = [c['id'] for c in new_chunks]
            
            elif decision["action"] == "expand":
                target = decision.get("target_chunk")
                if target:
                    neighbors = self.get_neighbors(target, window=2)
                    all_context.extend(neighbors)
                    trace_entry["target_chunk"] = target
                    trace_entry["neighbors_found"] = len(neighbors)
            
            self.reasoning_trace.append(trace_entry)
        
        # Final answer generation
        context_text = "\n\n---\n\n".join([
            f"[Source {i+1}] {chunk['text']}"
            for i, chunk in enumerate(all_context[:10])  # Use top 10 unique chunks
        ])
        
        final_prompt = f"""Based on the retrieved context, answer the user's question.

Context:
{context_text}

Question: {query}

Provide a comprehensive answer based only on the context above."""
        
        final_response = self.client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers based on provided context."},
                {"role": "user", "content": final_prompt}
            ],
            temperature=0.3,
            max_tokens=1500
        )
        
        total_tokens["prompt_tokens"] += final_response.usage.prompt_tokens
        total_tokens["completion_tokens"] += final_response.usage.completion_tokens
        
        return {
            "answer": final_response.choices[0].message.content,
            "reasoning_trace": self.reasoning_trace,
            "context_chunks": all_context,
            "steps_taken": len(self.reasoning_trace),
            "usage": total_tokens
        }
    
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
