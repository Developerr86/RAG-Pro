"""Vectorless RAG implementation using PageIndex hierarchical tree structure.

This module implements the PageIndex approach from VectifyAI, which uses
a hierarchical tree index instead of vector embeddings for document retrieval.
"""
import json
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from openai import OpenAI
from utils.config import load_env_config
from utils.text_utils import clean_text


@dataclass
class TreeNode:
    """A node in the PageIndex tree structure."""
    node_id: str
    title: str
    start_index: int
    end_index: int
    summary: str
    level: int = 0
    children: List['TreeNode'] = field(default_factory=list)
    parent: Optional['TreeNode'] = None
    content: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "title": self.title,
            "start_index": self.start_index,
            "end_index": self.end_index,
            "summary": self.summary,
            "level": self.level,
            "children": [child.to_dict() for child in self.children]
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any], parent: Optional['TreeNode'] = None, level: int = 0) -> 'TreeNode':
        node = cls(
            node_id=data.get("node_id", ""),
            title=data.get("title", ""),
            start_index=data.get("start_index", 0),
            end_index=data.get("end_index", 0),
            summary=data.get("summary", ""),
            level=level,
            parent=parent,
            content=data.get("content", "")
        )
        
        if "nodes" in data:
            for child_data in data["nodes"]:
                child = cls.from_dict(child_data, parent=node, level=level + 1)
                node.children.append(child)
        elif "children" in data:
            for child_data in data["children"]:
                child = cls.from_dict(child_data, parent=node, level=level + 1)
                node.children.append(child)
        
        return node
    
    def get_path(self) -> str:
        """Get full path from root to this node."""
        if self.parent:
            return f"{self.parent.get_path()} > {self.title}"
        return self.title


class PageIndexBuilder:
    """Builds hierarchical tree index from documents."""
    
    def __init__(self):
        config = load_env_config()
        self.client = OpenAI(
            base_url=config['OPENAI_API_BASE'],
            api_key=config['OPENAI_API_KEY']
        )
        self.model_id = config['MODEL_ID']
    
    def _get_page_content(self, document_text: str, page_num: int, chars_per_page: int = 3000) -> str:
        """Extract content for a specific page."""
        start = (page_num - 1) * chars_per_page
        end = page_num * chars_per_page
        return document_text[start:end]
    
    def _estimate_pages(self, document_text: str, chars_per_page: int = 3000) -> int:
        """Estimate number of pages in document."""
        return max(1, len(document_text) // chars_per_page)
    
    def _generate_tree_structure(
        self, 
        document_text: str, 
        doc_id: str,
        max_pages: int = 20
    ) -> Dict[str, Any]:
        """Use LLM to generate hierarchical tree structure from document."""
        
        # Sample beginning, middle, and end of document
        total_chars = len(document_text)
        sample_size = min(8000, total_chars // 3)
        
        beginning = document_text[:sample_size]
        middle_start = total_chars // 2 - sample_size // 2
        middle = document_text[middle_start:middle_start + sample_size]
        end = document_text[-sample_size:] if total_chars > sample_size else ""
        
        system_prompt = f"""You are a document structure analyzer. Your task is to create a hierarchical 
"Table of Contents" tree structure from a document. 

Analyze the document samples and create a tree with the following JSON structure:
{{
    "node_id": "0001",
    "title": "Document Title",
    "start_index": 1,
    "end_index": N,
    "summary": "Brief summary of this section",
    "nodes": [
        {{
            "node_id": "0002",
            "title": "Section Title",
            "start_index": 1,
            "end_index": 5,
            "summary": "Section summary",
            "nodes": [...]
        }}
    ]
}}

Guidelines:
- Create a logical hierarchy (chapters > sections > subsections)
- Assign realistic page numbers (start_index, end_index) based on content flow
- Write concise but informative summaries for each node
- Limit to 2-3 levels of depth
- Ensure page ranges are sequential and cover the full document
"""
        
        user_prompt = f"""Analyze this document and generate its hierarchical tree structure.

Document ID: {doc_id}
Estimated pages: {self._estimate_pages(document_text)}

--- DOCUMENT BEGINNING ---
{beginning[:2000]}

--- DOCUMENT MIDDLE ---
{middle[:2000]}

--- DOCUMENT END ---
{end[:2000]}

Generate the tree structure JSON:"""
        
        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,
            max_tokens=3000,
            response_format={"type": "json_object"}
        )
        
        return json.loads(response.choices[0].message.content)
    
    def build_index(self, document_text: str, doc_id: str) -> TreeNode:
        """Build hierarchical tree index from document."""
        tree_dict = self._generate_tree_structure(document_text, doc_id)
        root = TreeNode.from_dict(tree_dict)
        
        # Store document text for later content retrieval
        self._store_node_content(root, document_text)
        
        return root
    
    def _store_node_content(self, node: TreeNode, document_text: str, chars_per_page: int = 3000):
        """Store actual content for each node based on page range."""
        start_char = (node.start_index - 1) * chars_per_page
        end_char = node.end_index * chars_per_page
        node.content = document_text[start_char:end_char]
        
        for child in node.children:
            self._store_node_content(child, document_text, chars_per_page)


class VectorlessRAG:
    """Vectorless RAG using PageIndex tree structure for reasoning-based retrieval."""
    
    def __init__(self):
        """Initialize Vectorless RAG."""
        config = load_env_config()
        self.client = OpenAI(
            base_url=config['OPENAI_API_BASE'],
            api_key=config['OPENAI_API_KEY']
        )
        self.model_id = config['MODEL_ID']
        
        self.tree_builder = PageIndexBuilder()
        self.document_trees: Dict[str, TreeNode] = {}
        self.reasoning_trace: List[Dict[str, Any]] = []
    
    def index_document(self, document_text: str, doc_id: str) -> Dict[str, Any]:
        """Index a document by building its tree structure."""
        tree = self.tree_builder.build_index(document_text, doc_id)
        self.document_trees[doc_id] = tree
        
        # Count nodes
        def count_nodes(node: TreeNode) -> int:
            return 1 + sum(count_nodes(child) for child in node.children)
        
        return {
            "document_id": doc_id,
            "tree_root": tree.title,
            "total_nodes": count_nodes(tree),
            "pages_covered": f"{tree.start_index}-{tree.end_index}"
        }
    
    def _get_tree_summary(self, node: TreeNode, max_depth: int = 3) -> str:
        """Get a simplified tree representation for LLM."""
        lines = []
        indent = "  " * node.level
        lines.append(f"{indent}[{node.node_id}] {node.title} (p.{node.start_index}-{node.end_index})")
        lines.append(f"{indent}  Summary: {node.summary[:100]}...")
        
        if node.level < max_depth:
            for child in node.children:
                lines.append(self._get_tree_summary(child, max_depth))
        
        return "\n".join(lines)
    
    def _reasoning_retrieval(
        self, 
        query: str, 
        tree: TreeNode,
        max_iterations: int = 5
    ) -> Tuple[List[TreeNode], List[Dict[str, Any]]]:
        """Perform reasoning-based tree search to find relevant nodes."""
        
        self.reasoning_trace = []
        relevant_nodes = []
        current_node = tree
        
        for iteration in range(1, max_iterations + 1):
            # Get tree context
            tree_context = self._get_tree_summary(tree, max_depth=3)
            
            # Get current node's children info
            children_info = ""
            if current_node.children:
                children_info = "\n".join([
                    f"  [{child.node_id}] {child.title} - {child.summary[:80]}..."
                    for child in current_node.children[:10]
                ])
            
            system_prompt = f"""You are an expert document navigator. Your task is to find information in a document 
by navigating its table-of-contents tree structure.

Current Iteration: {iteration}/{max_iterations}

Available actions:
1. "drill_down" - Select a child node to explore deeper
2. "fetch_content" - Retrieve content from current node and its range
3. "check_sibling" - Look at sibling nodes for related information
4. "complete" - You have found sufficient information

Respond in JSON format:
{{
    "action": "drill_down|fetch_content|check_sibling|complete",
    "reasoning": "Your step-by-step reasoning",
    "selected_node_id": "ID of node to explore (for drill_down)",
    "selected_node_title": "Title of selected node",
    "relevance_score": 0.0-1.0,
    "confidence": 0.0-1.0
}}"""
            
            user_prompt = f"""Question: {query}

Document Tree Structure:
{tree_context}

Current Position: [{current_node.node_id}] {current_node.title}

Sub-sections available here:
{children_info if children_info else "No sub-sections (leaf node)"}

What action should you take to find the answer?"""
            
            response = self.client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.2,
                max_tokens=800,
                response_format={"type": "json_object"}
            )
            
            decision = json.loads(response.choices[0].message.content)
            
            trace_entry = {
                "iteration": iteration,
                "current_node": f"[{current_node.node_id}] {current_node.title}",
                "action": decision["action"],
                "reasoning": decision["reasoning"],
                "relevance_score": decision.get("relevance_score", 0.0),
                "confidence": decision.get("confidence", 0.0),
                "tokens_used": {
                    "prompt": response.usage.prompt_tokens,
                    "completion": response.usage.completion_tokens
                }
            }
            
            if decision["action"] == "complete":
                self.reasoning_trace.append(trace_entry)
                break
            
            elif decision["action"] == "fetch_content":
                relevant_nodes.append(current_node)
                trace_entry["fetched_node"] = f"[{current_node.node_id}] {current_node.title}"
                self.reasoning_trace.append(trace_entry)
                
                # Also check if we should continue
                if len(relevant_nodes) >= 3:  # Limit to 3 fetched nodes
                    break
            
            elif decision["action"] == "drill_down":
                selected_id = decision.get("selected_node_id")
                if selected_id:
                    # Find the selected child
                    for child in current_node.children:
                        if child.node_id == selected_id:
                            current_node = child
                            trace_entry["navigated_to"] = f"[{child.node_id}] {child.title}"
                            break
                self.reasoning_trace.append(trace_entry)
            
            elif decision["action"] == "check_sibling":
                if current_node.parent:
                    siblings = [
                        s for s in current_node.parent.children 
                        if s.node_id != current_node.node_id
                    ]
                    if siblings:
                        # Check first sibling
                        current_node = siblings[0]
                        trace_entry["navigated_to"] = f"[{current_node.node_id}] {current_node.title} (sibling)"
                self.reasoning_trace.append(trace_entry)
        
        return relevant_nodes, self.reasoning_trace
    
    def query(self, query: str, doc_id: Optional[str] = None) -> Dict[str, Any]:
        """Query using PageIndex tree search."""
        
        if not self.document_trees:
            return {
                "answer": "No documents indexed. Please index a document first.",
                "reasoning_trace": [],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0}
            }
        
        # Use first document if no doc_id specified
        if doc_id is None:
            doc_id = list(self.document_trees.keys())[0]
        
        tree = self.document_trees.get(doc_id)
        if not tree:
            return {
                "answer": f"Document {doc_id} not found.",
                "reasoning_trace": [],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0}
            }
        
        # Perform reasoning-based retrieval
        relevant_nodes, trace = self._reasoning_retrieval(query, tree)
        
        # Aggregate content from relevant nodes
        context_parts = []
        for node in relevant_nodes:
            context_parts.append(
                f"## {node.title} (Pages {node.start_index}-{node.end_index})\n"
                f"{node.content[:2000]}..."  # Limit content length
            )
        
        context = "\n\n".join(context_parts)
        
        # Generate answer
        final_prompt = f"""Answer the question based on the retrieved document sections.

Retrieved Context:
{context}

Question: {query}

Provide a comprehensive answer. If the information is not in the context, say so clearly."""
        
        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers based on provided document sections."},
                {"role": "user", "content": final_prompt}
            ],
            temperature=0.3,
            max_tokens=1500
        )
        
        # Calculate total tokens
        total_prompt_tokens = sum(
            step["tokens_used"]["prompt"] for step in trace
        ) + response.usage.prompt_tokens
        
        total_completion_tokens = sum(
            step["tokens_used"]["completion"] for step in trace
        ) + response.usage.completion_tokens
        
        return {
            "answer": response.choices[0].message.content,
            "reasoning_trace": trace,
            "retrieved_nodes": [
                {
                    "node_id": node.node_id,
                    "title": node.title,
                    "pages": f"{node.start_index}-{node.end_index}",
                    "path": node.get_path()
                }
                for node in relevant_nodes
            ],
            "usage": {
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "total_tokens": total_prompt_tokens + total_completion_tokens
            }
        }
    
    def get_tree_visualization(self, doc_id: Optional[str] = None) -> str:
        """Get a text visualization of the document tree."""
        if not self.document_trees:
            return "No documents indexed."
        
        if doc_id is None:
            doc_id = list(self.document_trees.keys())[0]
        
        tree = self.document_trees.get(doc_id)
        if not tree:
            return f"Document {doc_id} not found."
        
        def visualize_node(node: TreeNode, prefix: str = "") -> str:
            lines = [f"{prefix}[{node.node_id}] {node.title} (p.{node.start_index}-{node.end_index})"]
            for child in node.children:
                lines.append(visualize_node(child, prefix + "  "))
            return "\n".join(lines)
        
        return visualize_node(tree)
    
    def has_documents(self) -> bool:
        """Check if any documents are indexed."""
        return len(self.document_trees) > 0
    
    def get_document_count(self) -> int:
        """Get number of indexed documents."""
        return len(self.document_trees)
    
    def get_document_ids(self) -> list:
        """Get list of document IDs."""
        return list(self.document_trees.keys())
    
    def clear_documents(self):
        """Clear all indexed documents."""
        self.document_trees = {}
