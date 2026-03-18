"""Graph RAG implementation using Knowledge Graph with NetworkX."""
import json
import re
import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Set, Tuple
import networkx as nx
from openai import OpenAI
from utils.config import load_env_config
from utils.text_utils import chunk_text


def extract_json_from_response(content: str) -> Dict[str, Any]:
    """Extract and parse JSON from LLM response, handling common formatting issues.

    This function handles:
    - Markdown code blocks (```json ... ```)
    - Extra text before/after JSON
    - BOM and whitespace issues
    """
    content = content.strip()

    # Remove BOM if present
    if content.startswith('\ufeff'):
        content = content[1:]

    # Remove markdown code blocks if present
    if content.startswith('```json'):
        content = content[7:]
    elif content.startswith('```'):
        content = content[3:]

    # Remove trailing code block markers
    if '\n```' in content:
        content = content.split('\n```')[0]
    elif content.endswith('```'):
        content = content[:-3]

    content = content.strip()

    # Try to find JSON object in the content
    json_match = re.search(r'\{.*\}', content, re.DOTALL)
    if json_match:
        content = json_match.group(0)

    return json.loads(content)


class GraphRAG:
    """Graph RAG with Knowledge Graph using NetworkX for entity/relationship storage."""

    # Storage directory for persistence
    STORAGE_DIR = Path("./graph_db")

    def __init__(self):
        """Initialize Graph RAG with NetworkX knowledge graph."""
        config = load_env_config()
        self.client = OpenAI(
            base_url=config['OPENAI_API_BASE'],
            api_key=config['OPENAI_API_KEY']
        )
        self.model_id = config['MODEL_ID']

        self.graph = nx.MultiDiGraph()
        self.chunks: Dict[str, str] = {}
        self.doc_id: Optional[str] = None

        # Load persisted data if available
        self._load_from_disk()

        self.entity_extraction_prompt = """You are an entity extraction system. Given a text chunk, extract key entities (nodes) and their relationships (edges).

Extract entities as JSON:
{{
    "nodes": [
        {{"id": "entity_name", "type": "person|organization|concept|location|other", "description": "brief description"}}
    ],
    "edges": [
        {{"from": "entity1", "to": "entity2", "relationship": "relationship_type"}}
    ]
}}

Only output valid JSON, no explanations."""

        self.entity_extraction_user_prompt = """Extract entities and relationships from this text:

{chunk}

JSON:"""

        self.query_entity_extraction_prompt = """Given a user query, extract the key entities to search for in a knowledge graph.

Return as JSON:
{{
    "entities": ["entity1", "entity2", ...]
}}

Only output valid JSON, no explanations."""

        self.graph_query_prompt = """You are a graph traversal assistant. Given a user query and entities found in the knowledge graph, identify which nodes and edges are most relevant for answering the question.

Return as JSON:
{{
    "relevant_nodes": ["node1", "node2", ...],
    "reasoning": "brief explanation of why these nodes are relevant"
}}

Only output valid JSON, no explanations."""

    def _load_from_disk(self):
        """Load graph and chunks from disk if they exist."""
        try:
            # Create storage directory if it doesn't exist
            self.STORAGE_DIR.mkdir(parents=True, exist_ok=True)

            graph_file = self.STORAGE_DIR / "graph.json"
            chunks_file = self.STORAGE_DIR / "chunks.json"

            # Load graph
            if graph_file.exists():
                with open(graph_file, 'r', encoding='utf-8') as f:
                    graph_data = json.load(f)
                    # Reconstruct NetworkX graph from node-link format
                    self.graph = nx.node_link_graph(graph_data, edges="edges")
                    print(f"Loaded graph from disk: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")

            # Load chunks
            if chunks_file.exists():
                with open(chunks_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.chunks = data.get("chunks", {})
                    self.doc_id = data.get("doc_id")
                    print(f"Loaded {len(self.chunks)} chunks from disk")

        except Exception as e:
            print(f"Warning: Could not load graph data from disk: {e}")
            # Initialize with empty structures on error
            self.graph = nx.MultiDiGraph()
            self.chunks = {}
            self.doc_id = None

    def _save_to_disk(self):
        """Save graph and chunks to disk for persistence."""
        try:
            # Create storage directory if it doesn't exist
            self.STORAGE_DIR.mkdir(parents=True, exist_ok=True)

            # Save graph in node-link format (JSON serializable)
            graph_file = self.STORAGE_DIR / "graph.json"
            graph_data = nx.node_link_data(self.graph, edges="edges")
            with open(graph_file, 'w', encoding='utf-8') as f:
                json.dump(graph_data, f, indent=2, ensure_ascii=False)

            # Save chunks and metadata
            chunks_file = self.STORAGE_DIR / "chunks.json"
            with open(chunks_file, 'w', encoding='utf-8') as f:
                json.dump({
                    "chunks": self.chunks,
                    "doc_id": self.doc_id
                }, f, indent=2, ensure_ascii=False)

            print(f"Saved graph to disk: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")

        except Exception as e:
            print(f"Warning: Could not save graph data to disk: {e}")

    def index_document(self, document_text: str, doc_id: str, chunk_size: int = 1000) -> Dict[str, Any]:
        """Index a document by extracting entities and building a knowledge graph."""
        self.doc_id = doc_id
        self.graph = nx.MultiDiGraph()
        self.chunks = {}

        chunks = chunk_text(document_text, chunk_size=chunk_size, overlap=100)

        all_nodes = []
        all_edges = []

        for i, chunk in enumerate(chunks):
            chunk_id = f"{doc_id}_chunk_{i}"
            self.chunks[chunk_id] = chunk

            try:
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=[
                        {"role": "system", "content": self.entity_extraction_prompt},
                        {"role": "user", "content": self.entity_extraction_user_prompt.format(chunk=chunk[:2000])}
                    ],
                    temperature=0.2,
                    max_tokens=1500,
                    response_format={"type": "json_object"}
                )

                result = extract_json_from_response(response.choices[0].message.content)

                nodes = result.get("nodes", [])
                edges = result.get("edges", [])

                for node in nodes:
                    node_id = node.get("id", "").strip()
                    if node_id and node_id not in self.graph:
                        self.graph.add_node(
                            node_id,
                            type=node.get("type", "other"),
                            description=node.get("description", ""),
                            chunks=[chunk_id]
                        )
                    elif node_id in self.graph:
                        existing_chunks = self.graph.nodes[node_id].get("chunks", [])
                        if chunk_id not in existing_chunks:
                            existing_chunks.append(chunk_id)
                        self.graph.nodes[node_id]["chunks"] = existing_chunks

                    if node_id:
                        all_nodes.append(node_id)

                for edge in edges:
                    from_entity = edge.get("from", "").strip()
                    to_entity = edge.get("to", "").strip()
                    relationship = edge.get("relationship", "related_to")

                    if from_entity and to_entity and from_entity in self.graph and to_entity in self.graph:
                        self.graph.add_edge(
                            from_entity,
                            to_entity,
                            relationship=relationship,
                            chunk_id=chunk_id
                        )

                    if from_entity and to_entity:
                        all_edges.append((from_entity, to_entity, relationship))

            except json.JSONDecodeError as e:
                print(f"JSON parse error in chunk {i}: {e}")
                print(f"Response content (first 500 chars): {response.choices[0].message.content[:500]}...")
                continue
            except Exception as e:
                print(f"Error extracting entities from chunk {i}: {e}")
                continue

        # Save to disk after indexing
        self._save_to_disk()

        return {
            "document_id": doc_id,
            "chunks_indexed": len(chunks),
            "nodes_created": self.graph.number_of_nodes(),
            "edges_created": self.graph.number_of_edges()
        }

    def _extract_query_entities(self, query: str) -> List[str]:
        """Extract entities from the query using LLM."""
        try:
            response = self.client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": self.query_entity_extraction_prompt},
                    {"role": "user", "content": query}
                ],
                temperature=0.2,
                max_tokens=500,
                response_format={"type": "json_object"}
            )

            result = extract_json_from_response(response.choices[0].message.content)
            return result.get("entities", [])
        except json.JSONDecodeError as e:
            print(f"JSON parse error in query entities: {e}")
            print(f"Response content (first 500 chars): {response.choices[0].message.content[:500]}...")
            return []
        except Exception as e:
            print(f"Error extracting query entities: {e}")
            return []

    def _find_relevant_nodes(self, query: str, entities: List[str]) -> Tuple[Set[str], List[Dict[str, Any]]]:
        """Find relevant nodes in the graph based on query entities."""
        relevant_nodes: Set[str] = set()
        traversed_edges: List[Dict[str, Any]] = []

        for entity in entities:
            if entity in self.graph:
                relevant_nodes.add(entity)

            predecessors = list(self.graph.predecessors(entity))
            for pred in predecessors:
                relevant_nodes.add(pred)
                edge_data = self.graph.get_edge_data(pred, entity)
                if edge_data:
                    for key, data in edge_data.items():
                        traversed_edges.append({
                            "from": pred,
                            "to": entity,
                            "relationship": data.get("relationship", "related")
                        })

            successors = list(self.graph.successors(entity))
            for succ in successors:
                relevant_nodes.add(succ)
                edge_data = self.graph.get_edge_data(entity, succ)
                if edge_data:
                    for key, data in edge_data.items():
                        traversed_edges.append({
                            "from": entity,
                            "to": succ,
                            "relationship": data.get("relationship", "related")
                        })

        return relevant_nodes, traversed_edges

    def _get_subgraph_context(self, relevant_nodes: Set[str]) -> str:
        """Get context from the relevant subgraph nodes."""
        context_parts = []

        for node in relevant_nodes:
            if node in self.graph:
                node_data = self.graph.nodes[node]
                description = node_data.get("description", "")
                chunks = node_data.get("chunks", [])

                chunk_texts = []
                for chunk_id in chunks[:3]:
                    if chunk_id in self.chunks:
                        chunk_texts.append(self.chunks[chunk_id])

                context_parts.append(f"Entity: {node} ({node_data.get('type', 'other')})")
                if description:
                    context_parts.append(f" Description: {description}")
                if chunk_texts:
                    context_parts.append(f" Content: {' '.join(chunk_texts)[:500]}")
                context_parts.append("")

        return "\n".join(context_parts)

    def generate_answer(
        self,
        query: str,
        context: str,
        system_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate answer using graph context."""
        if system_prompt is None:
            system_prompt = """You are a helpful assistant that answers questions based on the provided knowledge graph context.
Answer the question using only the information from the context. If the context doesn't contain
the answer, say so clearly. Use the entity relationships to provide a comprehensive answer."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Knowledge Graph Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"}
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

    def query(self, query: str) -> Dict[str, Any]:
        """Complete Graph RAG pipeline: entity extraction, graph traversal, and answer generation."""
        query_entities = self._extract_query_entities(query)

        relevant_nodes, traversed_edges = self._find_relevant_nodes(query, query_entities)

        subgraph_context = self._get_subgraph_context(relevant_nodes)

        result = self.generate_answer(query, subgraph_context)

        graph_data = {
            "nodes": [
                {
                    "id": node,
                    "label": node,
                    "type": self.graph.nodes[node].get("type", "other")
                }
                for node in relevant_nodes if node in self.graph
            ],
            "edges": traversed_edges,
            "query_entities": query_entities,
            "total_nodes_visited": len(relevant_nodes),
            "total_edges_traversed": len(traversed_edges)
        }

        result["graph_data"] = graph_data
        result["reasoning_trace"] = [
            {
                "step": 1,
                "action": "entity_extraction",
                "reasoning": f"Extracted query entities: {', '.join(query_entities) if query_entities else 'none'}"
            },
            {
                "step": 2,
                "action": "graph_traversal",
                "reasoning": f"Traversed {len(relevant_nodes)} nodes and {len(traversed_edges)} edges"
            },
            {
                "step": 3,
                "action": "answer_generation",
                "reasoning": "Generated answer from subgraph context"
            }
        ]

        return result

    def has_documents(self) -> bool:
        """Check if graph has any documents."""
        return self.graph.number_of_nodes() > 0

    def get_document_count(self) -> int:
        """Get number of chunks indexed."""
        return len(self.chunks)

    def clear_collection(self):
        """Clear all documents from the graph."""
        self.graph = nx.MultiDiGraph()
        self.chunks = {}
        self.doc_id = None

        # Delete persisted files
        try:
            graph_file = self.STORAGE_DIR / "graph.json"
            chunks_file = self.STORAGE_DIR / "chunks.json"

            if graph_file.exists():
                graph_file.unlink()
            if chunks_file.exists():
                chunks_file.unlink()

            print("Cleared persisted graph data from disk")
        except Exception as e:
            print(f"Warning: Could not delete graph data files: {e}")
