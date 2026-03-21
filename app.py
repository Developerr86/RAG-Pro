"""Flask application for Multi-Mode Document Intelligence."""
import os
import hashlib
import json
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from io import BytesIO
import PyPDF2

from engine.traditional import TraditionalRAG
from engine.agentic import AgenticRAG
from engine.vectorless import VectorlessRAG
from engine.graph import GraphRAG
from engine.hybrid_keyword import HybridKeywordRAG
from utils.config import load_env_config
from utils.metrics import MetricsLogger

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size

# Ensure upload directory exists
Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True)

# Global state
rag_engines = {
    "traditional": None,
    "agentic": None,
    "vectorless": None,
    "graph": None,
    "hybrid": None
}

documents_indexed = {
    "traditional": False,
    "agentic": False,
    "vectorless": False,
    "graph": False,
    "hybrid": False
}

doc_info = {
    "traditional": None,
    "agentic": None,
    "vectorless": None,
    "graph": None,
    "hybrid": None
}

metrics_logger = MetricsLogger()


def initialize_engines():
    """Initialize RAG engines."""
    global rag_engines, documents_indexed

    if rag_engines["traditional"] is None:
        rag_engines["traditional"] = TraditionalRAG()
        if rag_engines["traditional"].has_documents():
            documents_indexed["traditional"] = True
            doc_info["traditional"] = {"name": "Previously indexed", "chunks": rag_engines["traditional"].get_document_count()}

    if rag_engines["agentic"] is None:
        rag_engines["agentic"] = AgenticRAG()
        if rag_engines["agentic"].has_documents():
            documents_indexed["agentic"] = True
            doc_info["agentic"] = {"name": "Previously indexed", "chunks": rag_engines["agentic"].get_document_count()}

    if rag_engines["vectorless"] is None:
        rag_engines["vectorless"] = VectorlessRAG()
        if rag_engines["vectorless"].has_documents():
            documents_indexed["vectorless"] = True
            doc_info["vectorless"] = {"name": "Previously indexed", "chunks": rag_engines["vectorless"].get_document_count()}

    if rag_engines["graph"] is None:
        rag_engines["graph"] = GraphRAG()
        if rag_engines["graph"].has_documents():
            documents_indexed["graph"] = True
            doc_info["graph"] = {"name": "Previously indexed", "chunks": rag_engines["graph"].get_document_count()}

    if rag_engines["hybrid"] is None:
        rag_engines["hybrid"] = HybridKeywordRAG()
        if rag_engines["hybrid"].has_documents():
            documents_indexed["hybrid"] = True
            doc_info["hybrid"] = {"name": "Previously indexed", "chunks": rag_engines["hybrid"].get_document_count()}


def extract_text_from_file(file_storage):
    """Extract text from uploaded file."""
    filename = secure_filename(file_storage.filename)
    file_content = file_storage.read()

    if filename.endswith('.pdf'):
        try:
            pdf_reader = PyPDF2.PdfReader(BytesIO(file_content))
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text, filename
        except Exception as e:
            raise ValueError(f"Error reading PDF: {e}")

    elif filename.endswith('.md') or filename.endswith('.txt'):
        return file_content.decode('utf-8'), filename

    else:
        raise ValueError("Unsupported file format. Please upload PDF, Markdown, or TXT files.")


@app.route('/')
def index():
    """Main page."""
    initialize_engines()
    return render_template('index.html')


@app.route('/api/status')
def api_status():
    """Get current status of all modes."""
    initialize_engines()

    status = {
        "traditional": {
            "indexed": documents_indexed["traditional"],
            "info": doc_info["traditional"]
        },
        "agentic": {
            "indexed": documents_indexed["agentic"],
            "info": doc_info["agentic"]
        },
        "vectorless": {
            "indexed": documents_indexed["vectorless"],
            "info": doc_info["vectorless"]
        },
        "graph": {
            "indexed": documents_indexed["graph"],
            "info": doc_info["graph"]
        },
        "hybrid": {
            "indexed": documents_indexed["hybrid"],
            "info": doc_info["hybrid"]
        }
    }

    return jsonify(status)


@app.route('/api/upload', methods=['POST'])
def upload_document():
    """Upload and index a document."""
    initialize_engines()

    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files['file']
    mode = request.form.get('mode', 'traditional')

    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    try:
        text, filename = extract_text_from_file(file)
        doc_id = hashlib.md5(text.encode()).hexdigest()[:8]

        if mode == "traditional":
            result = rag_engines["traditional"].index_document(text, doc_id)
            documents_indexed["traditional"] = True
            doc_info["traditional"] = {
                "name": filename,
                "chunks": result.get('chunks_indexed', 0)
            }

        elif mode == "agentic":
            result = rag_engines["agentic"].index_document(text, doc_id)
            documents_indexed["agentic"] = True
            doc_info["agentic"] = {
                "name": filename,
                "chunks": result.get('chunks_indexed', 0)
            }

        elif mode == "vectorless":
            result = rag_engines["vectorless"].index_document(text, doc_id)
            documents_indexed["vectorless"] = True
            doc_info["vectorless"] = {
                "name": filename,
                "chunks": result.get('total_nodes', 0)
            }

        elif mode == "graph":
            result = rag_engines["graph"].index_document(text, doc_id)
            documents_indexed["graph"] = True
            doc_info["graph"] = {
                "name": filename,
                "chunks": result.get('chunks_indexed', 0)
            }

        elif mode == "hybrid":
            result = rag_engines["hybrid"].index_document(text, doc_id)
            documents_indexed["hybrid"] = True
            doc_info["hybrid"] = {
                "name": filename,
                "chunks": result.get('chunks_indexed', 0)
            }

        return jsonify({
            "success": True,
            "message": f"Document indexed: {filename}",
            "document_id": doc_id,
            "mode": mode,
            "chunks": result.get('chunks_indexed', result.get('total_nodes', 0))
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat query."""
    initialize_engines()

    data = request.get_json()
    query = data.get('query', '')
    mode = data.get('mode', 'traditional')
    top_k = data.get('top_k', 5)
    max_steps = data.get('max_steps', 5)

    if not query:
        return jsonify({"error": "No query provided"}), 400

    # Check if document is indexed for this mode
    if not documents_indexed.get(mode, False):
        return jsonify({
            "error": f"No document indexed for {mode} mode. Please upload a document first."
        }), 400

    try:
        metrics_logger.start_query(query, mode)

        if mode == "traditional":
            engine = rag_engines["traditional"]

            metrics_logger.start_retrieval()
            result = engine.query(query, top_k=top_k)
            metrics_logger.end_retrieval()

            metrics_logger.log_tokens(
                result['usage']['prompt_tokens'],
                result['usage']['completion_tokens']
            )

        elif mode == "agentic":
            engine = rag_engines["agentic"]

            metrics_logger.start_retrieval()
            result = engine.query(query, max_steps=max_steps)
            metrics_logger.end_retrieval()

            metrics_logger.log_tokens(
                result['usage']['prompt_tokens'],
                result['usage']['completion_tokens']
            )
            metrics_logger.log_reasoning_trace(result.get('reasoning_trace', []))

        elif mode == "vectorless":
            engine = rag_engines["vectorless"]

            metrics_logger.start_retrieval()
            result = engine.query(query)
            metrics_logger.end_retrieval()

            metrics_logger.log_tokens(
                result['usage']['prompt_tokens'],
                result['usage']['completion_tokens']
            )
            metrics_logger.log_reasoning_trace(result.get('reasoning_trace', []))

        elif mode == "graph":
            engine = rag_engines["graph"]

            metrics_logger.start_retrieval()
            result = engine.query(query)
            metrics_logger.end_retrieval()

            metrics_logger.log_tokens(
                result['usage']['prompt_tokens'],
                result['usage']['completion_tokens']
            )
            metrics_logger.log_reasoning_trace(result.get('reasoning_trace', []))

        elif mode == "hybrid":
            engine = rag_engines["hybrid"]

            metrics_logger.start_retrieval()
            result = engine.query(query, top_k=top_k)
            metrics_logger.end_retrieval()

            metrics_logger.log_tokens(
                result['usage']['prompt_tokens'],
                result['usage']['completion_tokens']
            )

        metrics = metrics_logger.end_query()

        response = {
            "answer": result['answer'],
            "metrics": metrics.to_dict() if metrics else {},
        }

        if 'reasoning_trace' in result:
            response['reasoning_trace'] = result['reasoning_trace']

        if 'graph_data' in result:
            response['graph_data'] = result['graph_data']

        return jsonify(response)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/metrics')
def get_metrics():
    """Get metrics history."""
    return jsonify(metrics_logger.get_all_metrics())


@app.route('/api/clear', methods=['POST'])
def clear_documents():
    """Clear all documents."""
    initialize_engines()

    data = request.get_json() or {}
    mode = data.get('mode', 'all')

    try:
        if mode == 'all' or mode == 'traditional':
            rag_engines["traditional"].clear_collection()
            documents_indexed["traditional"] = False
            doc_info["traditional"] = None

        if mode == 'all' or mode == 'agentic':
            rag_engines["agentic"].clear_collection()
            documents_indexed["agentic"] = False
            doc_info["agentic"] = None

        if mode == 'all' or mode == 'vectorless':
            rag_engines["vectorless"].clear_documents()
            documents_indexed["vectorless"] = False
            doc_info["vectorless"] = None

        if mode == 'all' or mode == 'graph':
            rag_engines["graph"].clear_collection()
            documents_indexed["graph"] = False
            doc_info["graph"] = None

        if mode == 'all' or mode == 'hybrid':
            rag_engines["hybrid"].clear_collection()
            documents_indexed["hybrid"] = False
            doc_info["hybrid"] = None

        return jsonify({"success": True, "message": "Documents cleared"})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files."""
    return send_from_directory('static', filename)


if __name__ == '__main__':
    initialize_engines()
    app.run(debug=True, host='0.0.0.0', port=5000)
