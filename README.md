# LexiQuery Local 🤖📁

A privacy-first, 100% on-device document search and conversational copilot running entirely inside the web browser. 

Built by **The1Percent** (Ayush Khaitan) for **OSDHack 2026** under the theme **On-Device AI**.

---

## 🌟 Overview
**LexiQuery Local** is an offline Retrieval-Augmented Generation (RAG) assistant. It allows users to drag-and-drop PDF, TXT, or Markdown documents, parses them, splits them into semantic chunks, and generates vector representations to run vector similarity searches. When a user asks a question, the application retrieves the most relevant content and feeds it into a lightweight, local LLM to generate streamed answers—**with zero server dependencies and zero data leaving the local browser sandbox.**

### Key Features
- **100% Client-Side execution**: All model downloads, tokenization, embeddings, similarity searches, and text generations happen locally via WebAssembly.
- **Multilingual PDF Parsing**: Extract text directly from standard and complex documents using Mozilla's PDF.js client-side.
- **Web Worker Threading**: The AI engine runs inside a background Web Worker, ensuring model loads and heavy computation keep the UI scrolling at a fluid 60 FPS.
- **Persistent Local Caching**: Models are downloaded from Hugging Face Hub once and cached locally in the browser's Cache Storage. Subsequent loads are instant and function entirely without an internet connection.
- **Interactive Citations**: Clickable document references `[1]`, `[2]` highlight the exact extracted source blocks in the sidebar, providing full transparent audit trails.
- **Vibrant Dark-Mode Design**: Premium glassmorphism UI built with custom CSS variables, smooth state-transitions, and responsive grids.

---

## ⚠️ Problem Statement
In an era dominated by large cloud-based LLMs, analyzing corporate documentation, tax receipts, personal journals, or medical records raises severe data privacy concerns. Standard cloud-based search copilots require uploading confidential data to external servers, exposing it to potential data leaks and model re-training. Furthermore, developers or workers in remote, high-security, or offline environments cannot utilize cloud-based APIs.

## 💡 Solution: On-Device RAG
LexiQuery Local solves this by demonstrating that high-quality, semantic document search is fully achievable on consumer devices using modern browser capabilities. By compiling execution runtimes to WebAssembly and utilizing highly compressed quantized models, the entire intelligence stack is delivered as a static web bundle to the client's web browser.

---

## ⚙️ On-Device AI Architecture

### 1. Vector Embeddings
- **Model**: `Xenova/all-MiniLM-L6-v2` (ONNX format, ~90MB)
- **Role**: Converts text blocks into 384-dimensional dense vectors.
- **Vector Search Math**: Chunks and query vectors are pre-normalized to unit length ($\|V\| = 1$) during feature extraction. Consequently, the cosine similarity between the query vector $Q$ and any document chunk vector $D$ is calculated using a fast dot-product operation in JavaScript:
  $$\text{Cosine Similarity} = Q \cdot D = \sum_{i=1}^{384} Q_i D_i$$
  This allows sub-millisecond similarity scoring over hundreds of text chunks without any server-side database.

### 2. Local Text Generation (LLM)
- **Model**: `Xenova/Qwen1.5-0.5B-Chat` (Quantized to 4-bit/8-bit ONNX, ~350MB)
- **Role**: Evaluates the retrieved document contexts and streams the final synthesis response token-by-token.
- **Context Handling**: Automatically wraps retrieved snippets into a chat template using the model's native chat template syntax before passing it to the inference pipeline.

---

## 🛠️ Tech Stack
- **Core**: HTML5, Vanilla JavaScript ES Modules.
- **Styling**: Modern CSS3 (Glassmorphic layouts, HSL tokens, custom viewport scrollbars).
- **Libraries**:
  - [Transformers.js](https://huggingface.co/docs/transformers.js) (Hugging Face WebAssembly inference runtime)
  - [PDF.js](https://mozilla.github.io/pdf.js/) (Client-side PDF page rendering & text extraction)

---

## 🚀 Setup & Usage Instructions

Since LexiQuery Local is structured as a static single-page application with ES modules, **no build step, installation, or configuration is required**. You just need to run a local web server to bypass browser CORS rules for Web Workers.

### Option A: Using Node.js (Recommended)
Launch a local server using `npx`:
```bash
npx serve .
```

### Option B: Using Python
If you have Python installed, spin up the built-in HTTP server:
```bash
python -m http.server 8000
```

### Option C: VS Code Live Server
Right-click `index.html` and select **"Open with Live Server"**.

Open your browser and navigate to the local address (e.g., `http://localhost:3000` or `http://localhost:8000`).

---

## 📖 Quick Walkthrough
1. **Initialize the Models**: Click **"Load Models Offline"** in the left sidebar. This will fetch the models from Hugging Face Hub (approx. 440MB total) and save them to the browser cache.
2. **Import Knowledge Base**: Drag-and-drop a PDF or TXT file into the sidebar drop zone. The app will parse pages, divide the text, and calculate embeddings.
3. **Ask a Query**: Type your question into the chatbar (e.g. *"What are the deadlines for OSDHack?"* or *"Summarize the rules"*).
4. **Inspect Source Citations**: Click on the superscript numbers in the bot response. The app will highlight and scroll to the exact text chunk in the right panel.

---

## 📊 Performance & Limits
- **Execution Target**: Browser WebAssembly (single-thread fallback or multi-threaded CPU).
- **Latency**: Embedding takes ~15ms per chunk. LLM token generation runs at ~12-25 tokens/sec on standard laptop CPUs.
- **Known Limitations**:
  - First-time loading requires downloading 440MB of weights (subsequent loads are immediate).
  - The 0.5B model is optimized for concise context extraction; complex multi-hop logical reasoning may require a larger LLM.
- **Future Scope**:
  - Support WebGPU/WebNN for accelerated hardware execution.
  - Incorporate local IndexedDB vector indexing to persist document chunks between browser sessions.

---

## 📄 License
This project is open-source and licensed under the [MIT License](LICENSE).
