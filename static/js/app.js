// Multi-Mode Document Intelligence - Flask Frontend

let currentMode = 'traditional';
let selectedFile = null;
let isUploading = false;
let isProcessing = false;
let thinkingInterval = null;

// DOM Elements
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const fileName = document.getElementById('fileName');
const uploadBtn = document.getElementById('uploadBtn');
const uploadStatus = document.getElementById('uploadStatus');
const docStatusList = document.getElementById('docStatusList');
const clearBtn = document.getElementById('clearBtn');
const modeOptions = document.querySelectorAll('.mode-option');
const currentModeBadge = document.getElementById('currentModeBadge');
const chatContainer = document.getElementById('chatContainer');
const chatInput = document.getElementById('chatInput');
const sendBtn = document.getElementById('sendBtn');
const emptyState = document.getElementById('emptyState');
const topKSlider = document.getElementById('topK');
const topKValue = document.getElementById('topKValue');
const maxStepsRow = document.getElementById('maxStepsRow');
const maxStepsSlider = document.getElementById('maxSteps');
const maxStepsValue = document.getElementById('maxStepsValue');

// Thinking status messages
const thinkingMessages = [
    'Thinking',
    'Retrieving context',
    'Analyzing documents',
    'Processing information',
    'Generating response'
];

// Initialize
async function init() {
    await loadStatus();
    setupEventListeners();
}

// Load current status
async function loadStatus() {
    try {
        const response = await fetch('/api/status');
        const status = await response.json();
        updateDocStatus(status);
        updateUIForCurrentMode();
    } catch (error) {
        console.error('Error loading status:', error);
    }
}

// Update document status display
function updateDocStatus(status) {
    const modes = [
        { key: 'traditional', name: 'Traditional RAG' },
        { key: 'agentic', name: 'Agentic RAG' },
        { key: 'vectorless', name: 'Vectorless RAG' },
        { key: 'graph', name: 'Graph RAG' }
    ];
    
    let hasAnyDocs = false;
    docStatusList.innerHTML = modes.map(mode => {
        const modeStatus = status[mode.key];
        const hasDoc = modeStatus && modeStatus.indexed;
        if (hasDoc) hasAnyDocs = true;
        
        const count = modeStatus && modeStatus.info ? modeStatus.info.chunks : 0;
        
        return `
            <div class="doc-status-item ${hasDoc ? 'has-doc' : 'no-doc'}">
                <span class="doc-status-name">${mode.name}</span>
                ${hasDoc ? `<span class="doc-status-count">${count} chunks</span>` : ''}
            </div>
        `;
    }).join('');
    
    clearBtn.style.display = hasAnyDocs ? 'block' : 'none';
    
    // Enable/disable chat input based on current mode
    const currentModeStatus = status[currentMode];
    if (currentModeStatus && currentModeStatus.indexed) {
        chatInput.disabled = false;
        sendBtn.disabled = false;
        if (emptyState) {
            emptyState.style.display = 'none';
        }
    } else {
        chatInput.disabled = true;
        sendBtn.disabled = true;
        if (emptyState) {
            emptyState.style.display = 'flex';
            emptyState.innerHTML = `
                <div class="empty-state-icon">⚠️</div>
                <h3>Document Required</h3>
                <p>Please upload and index a document in the sidebar to begin</p>
            `;
        }
    }
}

// Setup event listeners
function setupEventListeners() {
    // Mode selection
    modeOptions.forEach(option => {
        option.addEventListener('click', () => {
            const mode = option.dataset.mode;
            selectMode(mode);
        });
    });
    
    // File upload
    dropZone.addEventListener('click', () => fileInput.click());
    
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });
    
    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });
    
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFileSelect(files[0]);
        }
    });
    
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileSelect(e.target.files[0]);
        }
    });
    
    uploadBtn.addEventListener('click', uploadFile);
    
    // Settings
    topKSlider.addEventListener('input', (e) => {
        topKValue.textContent = e.target.value;
    });
    
    maxStepsSlider.addEventListener('input', (e) => {
        maxStepsValue.textContent = e.target.value;
    });
    
    // Clear documents
    clearBtn.addEventListener('click', clearDocuments);
    
    // Chat
    chatInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });
    
    sendBtn.addEventListener('click', sendMessage);
}

// Select mode
function selectMode(mode) {
    currentMode = mode;
    
    // Update UI
    modeOptions.forEach(option => {
        option.classList.toggle('active', option.dataset.mode === mode);
    });
    
    // Update badge
    const modeNames = {
        traditional: 'Traditional RAG',
        agentic: 'Agentic RAG',
        vectorless: 'Vectorless RAG',
        graph: 'Graph RAG'
    };
    currentModeBadge.textContent = modeNames[mode];
    
    // Show/hide max steps for agentic mode
    maxStepsRow.style.display = mode === 'agentic' ? 'block' : 'none';
    
    // Update UI state
    updateUIForCurrentMode();
}

// Update UI based on current mode status
function updateUIForCurrentMode() {
    loadStatus();
}

// Handle file selection
function handleFileSelect(file) {
    const validTypes = ['.pdf', '.md', '.txt'];
    const fileExt = '.' + file.name.split('.').pop().toLowerCase();
    
    if (!validTypes.includes(fileExt)) {
        showUploadStatus('Invalid file type. Please upload PDF, Markdown, or TXT.', 'error');
        return;
    }
    
    selectedFile = file;
    fileName.textContent = file.name;
    uploadBtn.disabled = false;
}

// Upload file
async function uploadFile() {
    if (!selectedFile || isUploading) return;
    
    isUploading = true;
    uploadBtn.disabled = true;
    uploadBtn.textContent = 'Indexing...';
    
    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('mode', currentMode);
    
    try {
        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (response.ok) {
            showUploadStatus(`✓ ${result.message}`, 'success');
            selectedFile = null;
            fileName.textContent = '';
            fileInput.value = '';
            uploadBtn.disabled = true;
            await loadStatus();
        } else {
            showUploadStatus(`Error: ${result.error}`, 'error');
        }
    } catch (error) {
        showUploadStatus(`Error: ${error.message}`, 'error');
    } finally {
        isUploading = false;
        uploadBtn.textContent = 'Index Document';
    }
}

// Show upload status
function showUploadStatus(message, type) {
    uploadStatus.innerHTML = `<div class="alert alert-${type}">${message}</div>`;
    setTimeout(() => {
        uploadStatus.innerHTML = '';
    }, 5000);
}

// Clear documents
async function clearDocuments() {
    if (!confirm('Are you sure you want to clear all indexed documents?')) return;
    
    try {
        const response = await fetch('/api/clear', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ mode: 'all' })
        });
        
        if (response.ok) {
            showUploadStatus('✓ All documents cleared', 'success');
            chatContainer.innerHTML = `
                <div class="empty-state" id="emptyState">
                    <div class="empty-state-icon">📄</div>
                    <h3>Welcome</h3>
                    <p>Upload and index a document to begin chatting</p>
                </div>
            `;
            await loadStatus();
        }
    } catch (error) {
        showUploadStatus(`Error: ${error.message}`, 'error');
    }
}

// Show thinking indicator
function showThinkingIndicator() {
    const emptyState = document.getElementById('emptyState');
    if (emptyState) {
        emptyState.remove();
    }
    
    const indicator = document.createElement('div');
    indicator.className = 'thinking-indicator';
    indicator.id = 'thinkingIndicator';
    
    indicator.innerHTML = `
        <div class="loading"></div>
        <span class="thinking-status" id="thinkingStatus">${thinkingMessages[0]}...</span>
    `;
    
    chatContainer.appendChild(indicator);
    chatContainer.scrollTop = chatContainer.scrollHeight;
    
    // Animate through messages
    let messageIndex = 0;
    thinkingInterval = setInterval(() => {
        messageIndex = (messageIndex + 1) % thinkingMessages.length;
        const statusEl = document.getElementById('thinkingStatus');
        if (statusEl) {
            statusEl.textContent = thinkingMessages[messageIndex] + '...';
        }
    }, 2000);
}

// Remove thinking indicator
function removeThinkingIndicator() {
    if (thinkingInterval) {
        clearInterval(thinkingInterval);
        thinkingInterval = null;
    }
    
    const indicator = document.getElementById('thinkingIndicator');
    if (indicator) {
        indicator.remove();
    }
}

// Send message
async function sendMessage() {
    const query = chatInput.value.trim();
    if (!query || isProcessing) return;
    
    // Add user message
    addMessage(query, 'user');
    chatInput.value = '';
    
    isProcessing = true;
    sendBtn.disabled = true;
    sendBtn.textContent = '...';
    
    // Show thinking indicator
    showThinkingIndicator();
    
    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query: query,
                mode: currentMode,
                top_k: parseInt(topKSlider.value),
                max_steps: parseInt(maxStepsSlider.value)
            })
        });
        
        // Remove thinking indicator before showing response
        removeThinkingIndicator();
        
        const result = await response.json();
        
        if (response.ok) {
            addMessage(result.answer, 'assistant', result.metrics, result.reasoning_trace, result.graph_data);
        } else {
            addMessage(`Error: ${result.error}`, 'assistant');
        }
    } catch (error) {
        removeThinkingIndicator();
        addMessage(`Error: ${error.message}`, 'assistant');
    } finally {
        isProcessing = false;
        sendBtn.disabled = false;
        sendBtn.textContent = 'Send';
    }
}

// Render Markdown content
function renderMarkdown(text) {
    // Configure marked for safe rendering
    marked.setOptions({
        breaks: true,
        gfm: true,
        headerIds: false,
        mangle: false
    });
    
    try {
        return marked.parse(text);
    } catch (error) {
        console.error('Error parsing markdown:', error);
        return escapeHtml(text);
    }
}

// Add message to chat
function addMessage(content, role, metrics = null, reasoningTrace = null, graphData = null) {
    // Remove empty state if present
    const emptyState = document.getElementById('emptyState');
    if (emptyState) {
        emptyState.remove();
    }
    
    const messageDiv = document.createElement('div');
    messageDiv.className = `message message-${role}`;
    
    let metricsHtml = '';
    if (metrics && role === 'assistant') {
        metricsHtml = `
            <details class="message-metrics">
                <summary>View Metrics</summary>
                <div class="metrics-grid">
                    <div class="metric-item">
                        <div class="metric-value">${metrics.total_tokens || 0}</div>
                        <div class="metric-label">Tokens</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-value">${Math.round(metrics.retrieval_time_ms || 0)}ms</div>
                        <div class="metric-label">Retrieval</div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-value">${Math.round(metrics.total_latency_ms || 0)}ms</div>
                        <div class="metric-label">Latency</div>
                    </div>
                </div>
            </details>
        `;
    }
    
    let traceHtml = '';
    if (reasoningTrace && reasoningTrace.length > 0) {
        const traceItems = reasoningTrace.map((step, i) => `
            <div class="trace-item">
                <div class="trace-step">Step ${step.step || step.iteration || i + 1}</div>
                <div class="trace-action">${step.action}</div>
                <div class="trace-reasoning">${step.reasoning ? step.reasoning.substring(0, 100) + '...' : ''}</div>
            </div>
        `).join('');
        
        traceHtml = `
            <details class="trace-container">
                <summary>View Reasoning Trace</summary>
                ${traceItems}
            </details>
        `;
    }
    
    let graphHtml = '';
    if (graphData && graphData.nodes && graphData.nodes.length > 0) {
        const graphContainerId = 'graph-' + Date.now();
        graphHtml = `
            <details class="graph-visualization-container">
                <summary>View Graph Traversal (${graphData.total_nodes_visited} nodes, ${graphData.total_edges_traversed} edges)</summary>
                <div id="${graphContainerId}" class="graph-canvas"></div>
            </details>
        `;
        
        setTimeout(() => {
            renderGraph(graphContainerId, graphData);
        }, 100);
    }
    
    // Render content as Markdown for assistant, escape HTML for user
    const contentHtml = role === 'assistant' 
        ? renderMarkdown(content)
        : escapeHtml(content);
    
    messageDiv.innerHTML = `
        <div class="message-content">${contentHtml}</div>
        ${metricsHtml}
        ${traceHtml}
        ${graphHtml}
    `;
    
    chatContainer.appendChild(messageDiv);
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

// Render graph visualization
function renderGraph(containerId, graphData) {
    const container = document.getElementById(containerId);
    if (!container) return;
    
    const nodes = graphData.nodes.map(node => ({
        id: node.id,
        label: node.label,
        title: `Type: ${node.type}`
    }));
    
    const edges = graphData.edges.map((edge, idx) => ({
        from: edge.from,
        to: edge.to,
        label: edge.relationship,
        arrows: 'to'
    }));
    
    const data = {
        nodes: new vis.DataSet(nodes),
        edges: new vis.DataSet(edges)
    };
    
    const options = {
        nodes: {
            color: {
                background: '#6F4E37',
                border: '#4A3428',
                highlight: {
                    background: '#8B6F4E',
                    border: '#6F4E37'
                }
            },
            font: {
                color: '#FFFFFF',
                face: 'Georgia, serif'
            },
            shape: 'box',
            margin: 10
        },
        edges: {
            color: {
                color: '#6F4E37',
                highlight: '#8B6F4E'
            },
            font: {
                color: '#6F4E37',
                size: 12,
                face: 'Georgia, serif'
            },
            arrows: 'to',
            smooth: {
                type: 'continuous'
            }
        },
        physics: {
            stabilization: true,
            barnesHut: {
                gravitationalConstant: -2000,
                springConstant: 0.04
            }
        }
    };
    
    new vis.Network(container, data, options);
}

// Escape HTML
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Initialize app
init();
