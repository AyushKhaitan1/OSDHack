// Select DOM elements
const loadModelsBtn = document.getElementById('load-models-btn');
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const docListContainer = document.getElementById('doc-list-container');
const chatViewport = document.getElementById('chat-viewport');
const chatInput = document.getElementById('chat-input');
const sendBtn = document.getElementById('send-btn');
const chatDocCount = document.getElementById('chat-doc-count');
const citationsContainer = document.getElementById('citations-container');

// Responsive UI elements
const sidebarToggle = document.getElementById('sidebar-toggle');
const drawerToggle = document.getElementById('drawer-toggle');
const backdrop = document.getElementById('backdrop');
const sidebar = document.querySelector('.sidebar');
const rightDrawer = document.querySelector('.right-drawer');
const closeSidebarBtn = document.getElementById('close-sidebar-btn');
const closeDrawerBtn = document.getElementById('close-drawer-btn');

// Progress element states
const embedStatus = document.getElementById('embed-status');
const embedProgress = document.getElementById('embed-progress');
const llmStatus = document.getElementById('llm-status');
const llmProgress = document.getElementById('llm-progress');

// Loading overlay elements
const loadingOverlay = document.getElementById('loading-overlay');
const overlayText = document.getElementById('overlay-text');

// System state variables
let aiWorker = null;
let loadedDocuments = [];
let chunksStore = [];
let chatHistory = [];
let isModelLoaded = false;
let isGenerating = false;
let currentAssistantMessageDiv = null;
let currentResponseText = '';
let activeQueryCitations = [];

// Initialize Web Worker
function initWorker() {
    aiWorker = new Worker('worker.js', { type: 'module' });

    // Handle worker compilation or loading errors
    aiWorker.onerror = (error) => {
        console.error('Worker error:', error);
        showSystemMessage(`Worker failed to load: ${error.message || 'Check browser console.'}`, 'error');
        loadModelsBtn.disabled = false;
        loadModelsBtn.textContent = 'Load Models Offline';
    };

    // Handle messages from the background worker
    aiWorker.addEventListener('message', (event) => {
        const { type, status, model, loaded, total, percentage, count, current, embeddings, embedding, token, text, error } = event.data;

        switch (type) {
            case 'status':
                handleWorkerStatus(status, model, count);
                break;
            case 'progress':
                handleWorkerProgress(model, percentage);
                break;
            case 'embedding_progress':
                updateOverlayProgress(current, count);
                break;
            case 'embedding_complete':
                saveEmbeddings(embeddings);
                break;
            case 'query_embedding_complete':
                runRAG(embedding);
                break;
            case 'token':
                appendResponseToken(token);
                break;
            case 'generation_complete':
                finalizeResponse(text);
                break;
            case 'error':
                showSystemMessage(`Worker Error: ${error}`, 'error');
                hideOverlay();
                break;
        }
    });
}

// 1. Worker Status Handler
function handleWorkerStatus(status, model, count) {
    if (status === 'loading') {
        if (model === 'embedding') {
            embedStatus.textContent = 'Loading...';
            embedStatus.style.color = 'var(--accent-cyan)';
        } else if (model === 'llm') {
            llmStatus.textContent = 'Loading...';
            llmStatus.style.color = 'var(--accent-cyan)';
        }
    } 
    else if (status === 'ready') {
        if (model === 'embedding') {
            embedStatus.textContent = 'Ready';
            embedStatus.style.color = '#10b981';
            embedProgress.style.width = '100%';
        } else if (model === 'llm') {
            llmStatus.textContent = 'Ready';
            llmStatus.style.color = '#10b981';
            llmProgress.style.width = '100%';
        }
    } 
    else if (status === 'all_ready') {
        isModelLoaded = true;
        loadModelsBtn.textContent = 'AI Models Ready';
        loadModelsBtn.disabled = true;
        chatInput.disabled = false;
        chatInput.placeholder = 'Ask a question about your documents...';
        showSystemMessage('On-device AI engines successfully initialized offline. Drop files to begin RAG.', 'system');
    }
    else if (status === 'embedding_start') {
        showOverlay('Analyzing Documents...', `Generating vector representations for ${count} text blocks.`);
    }
}

// 2. Worker Download Progress Handler
function handleWorkerProgress(model, percentage) {
    // Determine which bar to update
    // If the library sends 0-100, use it directly. If it sends 0-1, multiply by 100.
    const roundedPercent = percentage > 1 ? Math.round(percentage) : Math.round(percentage * 100);
    // Note: Model parameter will check if it's embed or llm based on download URI
    if (model.includes('all-MiniLM') || model.includes('onnx/model')) {
        embedStatus.textContent = `Downloading (${roundedPercent}%)`;
        embedProgress.style.width = `${roundedPercent}%`;
    } else {
        llmStatus.textContent = `Downloading (${roundedPercent}%)`;
        llmProgress.style.width = `${roundedPercent}%`;
    }
}

// 3. Document Chunk Indexation Progress
function updateOverlayProgress(current, total) {
    overlayText.textContent = `Indexing Block ${current} of ${total}`;
    const percentage = Math.round((current / total) * 100);
    overlayText.nextElementSibling.textContent = `Generating on-device vector embeddings: ${percentage}%`;
}

// 4. Save Embeddings in client memory store
let pendingChunks = [];
function saveEmbeddings(embeddings) {
    if (embeddings.length !== pendingChunks.length) {
        showSystemMessage('Error indexing documents: embedding vector count mismatch.', 'error');
        hideOverlay();
        return;
    }

    // Attach embedding vectors to their corresponding text chunks
    for (let i = 0; i < pendingChunks.length; i++) {
        pendingChunks[i].embedding = embeddings[i];
        chunksStore.push(pendingChunks[i]);
    }

    pendingChunks = [];
    hideOverlay();
    
    // Update dashboard metadata
    updateDocumentDashboard();
    showSystemMessage('Knowledge base successfully updated and indexed.', 'system');
}

// 5. RAG Retrieval & Prompt Routing
function runRAG(queryEmbedding) {
    if (chunksStore.length === 0) {
        showSystemMessage('Knowledge store is empty. Please upload documents first.', 'error');
        return;
    }

    // Calculate dot products (cosine similarity since vectors are pre-normalized)
    const scoredChunks = chunksStore.map(chunk => {
        let similarity = 0;
        for (let i = 0; i < queryEmbedding.length; i++) {
            similarity += queryEmbedding[i] * chunk.embedding[i];
        }
        return { ...chunk, similarity };
    });

    // Sort by descending similarity and pick top-k (k = 4)
    scoredChunks.sort((a, b) => b.similarity - a.similarity);
    const topK = scoredChunks.slice(0, 4).filter(c => c.similarity > 0.15); // threshold 0.15

    if (topK.length === 0) {
        // Fallback context if nothing matches
        activeQueryCitations = [];
        triggerLLMGeneration("No relevant context found in documents.", chatInput.value);
    } else {
        activeQueryCitations = topK;
        
        // Assemble consolidated context
        const contextStr = topK.map((chunk, idx) => `[Document ${idx + 1}] Source: ${chunk.docName} ${chunk.page ? `(Page ${chunk.page})` : ''}\nContent: ${chunk.text}`).join('\n\n');
        
        renderCitations(topK);
        triggerLLMGeneration(contextStr, chatInput.value);
    }
}

// 6. Token stream accumulator
function appendResponseToken(token) {
    if (!currentAssistantMessageDiv) {
        // Create bot response bubble if it doesn't exist
        currentAssistantMessageDiv = createChatBubble('assistant', '');
        chatViewport.appendChild(currentAssistantMessageDiv);
        
        // Hide empty state if it's there
        const emptyState = document.getElementById('empty-state');
        if (emptyState) emptyState.style.display = 'none';
    }

    currentResponseText += token;
    
    // Format current message text (renders inline markdown, links & citations)
    const formattedHtml = formatMarkdown(currentResponseText);
    currentAssistantMessageDiv.querySelector('.message-content').innerHTML = formattedHtml + '<span class="cursor-blink"></span>';
    
    // Autoscroll chat viewport to bottom
    chatViewport.scrollTop = chatViewport.scrollHeight;
}

// 7. Text generation completed
function finalizeResponse(fullText) {
    isGenerating = false;
    sendBtn.disabled = false;
    chatInput.disabled = false;
    chatInput.focus();

    // Final clean render of response (removes blinking cursor)
    if (currentAssistantMessageDiv) {
        currentAssistantMessageDiv.querySelector('.message-content').innerHTML = formatMarkdown(fullText);
    }

    // Save exchange to chatbot history
    chatHistory.push({ role: 'user', content: chatInput.value });
    chatHistory.push({ role: 'assistant', content: fullText });
    
    // Clear input
    chatInput.value = '';
    chatInput.style.height = 'auto';
    currentAssistantMessageDiv = null;
    currentResponseText = '';
}

// Trigger text-generation in the worker
function triggerLLMGeneration(context, query) {
    const systemPrompt = "You are a helpful on-device assistant. You are given context extracted from private documents. Answer the user's question accurately using only the context information provided. If the answer cannot be found in the context, state that you do not know based on the documents. Keep responses concise and factual.";

    aiWorker.postMessage({
        type: 'generate',
        data: {
            systemPrompt,
            query,
            context,
            history: chatHistory.slice(-4) // Keep last 2 exchanges (4 messages) for context
        }
    });
}

// HTML & Markdown formatting utility
function formatMarkdown(text) {
    // 1. Basic escaping
    let html = text
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');

    // 2. Bold text (**text**)
    html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');

    // 3. Code blocks (```code```)
    html = html.replace(/```([\s\S]*?)```/g, '<pre><code>$1</code></pre>');

    // 4. Inline code (`code`)
    html = html.replace(/`(.*?)`/g, '<code>$1</code>');

    // 5. Dynamic Citation parsing [Document X] or citation numbers [1], [2] -> clickable links
    html = html.replace(/\[Document (\d+)\]/gi, '<span class="citation-ref" data-index="$1">$1</span>');
    html = html.replace(/\[(\d+)\]/g, '<span class="citation-ref" data-index="$1">$1</span>');

    // 6. Paragraph / line breaks
    html = html.split('\n').map(para => {
        if (para.startsWith('<pre>') || para.endsWith('</pre>')) return para;
        return `<p>${para}</p>`;
    }).join('');

    return html;
}

// Render citation list in the right panel
function renderCitations(citations) {
    citationsContainer.innerHTML = '';
    
    citations.forEach((citation, idx) => {
        const indexNumber = idx + 1;
        const scorePercentage = Math.round(citation.similarity * 100);
        
        const card = document.createElement('div');
        card.className = 'citation-card';
        card.setAttribute('data-citation-idx', indexNumber);
        card.innerHTML = `
            <div class="citation-meta">
                <span class="citation-index">[${indexNumber}]</span>
                <span class="citation-score">Relevance: ${scorePercentage}%</span>
            </div>
            <div class="citation-text">"${citation.text}"</div>
            <div class="citation-source">${citation.docName} ${citation.page ? `(Page ${citation.page})` : ''}</div>
        `;
        
        citationsContainer.appendChild(card);
    });

    // Attach click events on citation nodes in chat message bubbles to highlight source cards
    setTimeout(() => {
        document.querySelectorAll('.citation-ref').forEach(ref => {
            ref.addEventListener('click', (e) => {
                const idx = e.target.getAttribute('data-index');
                const targetCard = document.querySelector(`[data-citation-idx="${idx}"]`);
                if (targetCard) {
                    // Slide drawer open on mobile viewports
                    rightDrawer.classList.add('active');
                    backdrop.classList.add('active');

                    // Remove highlights from others
                    document.querySelectorAll('.citation-card').forEach(c => c.classList.remove('highlighted'));
                    targetCard.classList.add('highlighted');
                    targetCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                }
            });
        });
    }, 100);
}

// Chunker Utility (Recursive Sliding Window)
function chunkText(text, docName, isPdf = false, pagesText = []) {
    const chunkSize = 500;
    const overlap = 100;
    const chunks = [];

    if (isPdf && pagesText.length > 0) {
        pagesText.forEach(({ pageNum, text: pageText }) => {
            if (!pageText.trim()) return;
            
            let start = 0;
            while (start < pageText.length) {
                const end = Math.min(start + chunkSize, pageText.length);
                const chunkStr = pageText.substring(start, end).trim();
                
                if (chunkStr.length > 30) {
                    chunks.push({
                        text: chunkStr,
                        docName,
                        page: pageNum,
                        embedding: null
                    });
                }
                start += (chunkSize - overlap);
            }
        });
    } else {
        let start = 0;
        while (start < text.length) {
            const end = Math.min(start + chunkSize, text.length);
            const chunkStr = text.substring(start, end).trim();
            
            if (chunkStr.length > 30) {
                chunks.push({
                    text: chunkStr,
                    docName,
                    page: null,
                    embedding: null
                });
            }
            start += (chunkSize - overlap);
        }
    }
    return chunks;
}

// Extract Text from loaded files
async function processUploadedFile(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();

        if (file.name.endsWith('.pdf')) {
            reader.onload = async (e) => {
                try {
                    const arrayBuffer = e.target.result;
                    const pdf = await pdfjsLib.getDocument({ data: arrayBuffer }).promise;
                    const pagesText = [];
                    let fullText = '';
                    
                    for (let p = 1; p <= pdf.numPages; p++) {
                        const page = await pdf.getPage(p);
                        const textContent = await page.getTextContent();
                        const pageStr = textContent.items.map(item => item.str).join(' ');
                        pagesText.push({ pageNum: p, text: pageStr });
                        fullText += pageStr + '\n';
                    }
                    
                    resolve({ text: fullText, pagesText, isPdf: true });
                } catch (err) {
                    reject(err);
                }
            };
            reader.readAsArrayBuffer(file);
        } else {
            // TXT or MD files
            reader.onload = (e) => {
                resolve({ text: e.target.result, pagesText: [], isPdf: false });
            };
            reader.onerror = (err) => reject(err);
            reader.readAsText(file);
        }
    });
}

// 8. Handle file queueing & embedding calculations
async function handleFiles(files) {
    closeResponsiveMenus();
    if (!isModelLoaded) {
        showSystemMessage('Please initialize and load AI models before importing documents.', 'error');
        return;
    }

    const filesArray = Array.from(files);
    if (filesArray.length === 0) return;

    showOverlay('Parsing Files...', 'Extracting content from documents.');

    const newChunks = [];
    
    for (const file of filesArray) {
        // Prevent duplicate loads
        if (loadedDocuments.some(doc => doc.name === file.name)) {
            continue;
        }

        try {
            const { text, pagesText, isPdf } = await processUploadedFile(file);
            const fileChunks = chunkText(text, file.name, isPdf, pagesText);
            
            if (fileChunks.length === 0) {
                showSystemMessage(`Document "${file.name}" has no readable text.`, 'error');
                continue;
            }

            loadedDocuments.push({
                id: file.name + '-' + Date.now(),
                name: file.name,
                size: file.size,
                type: file.name.substring(file.name.lastIndexOf('.')),
                chunkCount: fileChunks.length
            });

            newChunks.push(...fileChunks);
        } catch (err) {
            console.error(err);
            showSystemMessage(`Failed to read "${file.name}": ${err.message}`, 'error');
        }
    }

    if (newChunks.length > 0) {
        pendingChunks = newChunks;
        // Request Web Worker to generate embeddings
        aiWorker.postMessage({
            type: 'embed_chunks',
            data: { chunks: newChunks.map(c => c.text) }
        });
    } else {
        hideOverlay();
    }
}

// 9. Helper UI builders
function createChatBubble(role, content) {
    const div = document.createElement('div');
    div.className = `message-bubble ${role}`;
    
    const avatar = document.createElement('div');
    avatar.className = 'avatar';
    avatar.textContent = role === 'user' ? 'U' : 'AI';

    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';
    contentDiv.innerHTML = formatMarkdown(content);

    div.appendChild(avatar);
    div.appendChild(contentDiv);
    return div;
}

function showSystemMessage(text, type = 'system') {
    const chatBubble = document.createElement('div');
    chatBubble.style.width = '100%';
    chatBubble.style.margin = '8px 0';
    chatBubble.style.textAlign = 'center';
    chatBubble.style.fontSize = '0.8rem';
    chatBubble.style.animation = 'fadeIn 0.3s ease';
    
    if (type === 'error') {
        chatBubble.style.color = 'var(--accent-pink)';
        chatBubble.innerHTML = `⚠️ <strong>System:</strong> ${text}`;
    } else {
        chatBubble.style.color = 'var(--accent-cyan)';
        chatBubble.innerHTML = `⚙️ <strong>System:</strong> ${text}`;
    }
    
    chatViewport.appendChild(chatBubble);
    chatViewport.scrollTop = chatViewport.scrollHeight;
}

function updateDocumentDashboard() {
    docListContainer.innerHTML = '';
    
    let totalChunks = chunksStore.length;
    chatDocCount.textContent = `${loadedDocuments.length} document${loadedDocuments.length === 1 ? '' : 's'} indexed (${totalChunks} chunks)`;

    loadedDocuments.forEach(doc => {
        const item = document.createElement('div');
        item.className = 'doc-item';
        item.innerHTML = `
            <div>
                <div class="doc-name" title="${doc.name}">${doc.name}</div>
                <div class="doc-meta">${doc.chunkCount} chunks • ${(doc.size / 1024).toFixed(1)} KB</div>
            </div>
            <button class="remove-doc-btn" data-doc-name="${doc.name}">✕</button>
        `;
        docListContainer.appendChild(item);
    });

    // Hook delete buttons
    document.querySelectorAll('.remove-doc-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            const docName = e.target.getAttribute('data-doc-name');
            removeDocument(docName);
        });
    });
}

function removeDocument(docName) {
    // Filter out document from list
    loadedDocuments = loadedDocuments.filter(d => d.name !== docName);
    
    // Filter out chunks from database
    chunksStore = chunksStore.filter(c => c.docName !== docName);
    
    updateDocumentDashboard();
    showSystemMessage(`Removed document "${docName}" from workspace.`, 'system');
}

function showOverlay(title, subtitle) {
    loadingOverlay.style.display = 'flex';
    overlayText.textContent = title;
    overlayText.nextElementSibling.textContent = subtitle;
}

function hideOverlay() {
    loadingOverlay.style.display = 'none';
}

// 10. Event Listeners
loadModelsBtn.addEventListener('click', () => {
    loadModelsBtn.disabled = true;
    loadModelsBtn.textContent = 'Initializing engine...';
    aiWorker.postMessage({ type: 'load_models' });
});

// Drop Zone Events
dropZone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', (e) => handleFiles(e.target.files));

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
    handleFiles(e.dataTransfer.files);
});

// Textarea auto-sizing & enter send events
chatInput.addEventListener('input', () => {
    chatInput.style.height = 'auto';
    chatInput.style.height = (chatInput.scrollHeight - 16) + 'px';
    sendBtn.disabled = !chatInput.value.trim() || isGenerating;
});

chatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
});

sendBtn.addEventListener('click', sendMessage);

function sendMessage() {
    const text = chatInput.value.trim();
    if (!text || isGenerating) return;

    closeResponsiveMenus();

    // UI states
    isGenerating = true;
    sendBtn.disabled = true;
    chatInput.disabled = true;

    // Render User Message bubble
    const userDiv = createChatBubble('user', text);
    chatViewport.appendChild(userDiv);
    
    const emptyState = document.getElementById('empty-state');
    if (emptyState) emptyState.style.display = 'none';

    chatViewport.scrollTop = chatViewport.scrollHeight;

    // Trigger vector RAG matching by calculating query embedding in background worker
    aiWorker.postMessage({
        type: 'embed_query',
        data: { query: text }
    });
}

// On Startup: Init web worker
initWorker();

// Mobile Responsive UI Event Listeners
sidebarToggle.addEventListener('click', () => {
    sidebar.classList.add('active');
    backdrop.classList.add('active');
});

drawerToggle.addEventListener('click', () => {
    rightDrawer.classList.add('active');
    backdrop.classList.add('active');
});

backdrop.addEventListener('click', closeResponsiveMenus);
closeSidebarBtn.addEventListener('click', closeResponsiveMenus);
closeDrawerBtn.addEventListener('click', closeResponsiveMenus);

function closeResponsiveMenus() {
    sidebar.classList.remove('active');
    rightDrawer.classList.remove('active');
    backdrop.classList.remove('active');
}
