import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2';

/**
 * Simple custom text streamer compatible with all versions of Transformers.js v2
 */
class SimpleTextStreamer {
    constructor(tokenizer, on_token) {
        this.tokenizer = tokenizer;
        this.on_token = on_token;
        this.tokenIds = [];
        this.decodedLength = 0;
    }

    put(value) {
        let newTokens = [];
        if (value && value.data) {
            newTokens = Array.from(value.data);
        } else if (Array.isArray(value)) {
            newTokens = value;
        } else {
            newTokens = [value];
        }

        this.tokenIds.push(...newTokens);

        const fullText = this.tokenizer.decode(this.tokenIds, {
            skip_special_tokens: true
        });

        const newText = fullText.substring(this.decodedLength);
        this.decodedLength = fullText.length;

        if (newText) {
            this.on_token(newText);
        }
    }

    end() {}
}

// Disable local model loading since we want to download directly from Hugging Face Hub.
env.allowLocalModels = false;

// Set high-speed mirror base URL (especially fast in Asia and globally for CDN caching)
env.remoteURL = 'https://hf-mirror.com/';

// Keep track of our pipelines
let embedderPipeline = null;
let generatorPipeline = null;

/**
 * Initialize embedding model
 */
async function getEmbedder(progress_callback) {
    if (!embedderPipeline) {
        embedderPipeline = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', {
            progress_callback
        });
    }
    return embedderPipeline;
}

/**
 * Initialize generation model
 */
async function getGenerator(progress_callback) {
    if (!generatorPipeline) {
        generatorPipeline = await pipeline('text-generation', 'Xenova/Qwen1.5-0.5B-Chat', {
            progress_callback
        });
    }
    return generatorPipeline;
}

// Listen for messages from the main thread
self.addEventListener('message', async (event) => {
    const { type, data } = event.data;

    try {
        if (type === 'load_models') {
            self.postMessage({ type: 'status', status: 'loading', model: 'embedding' });
            
            // Progress callback to send loading progress updates to the main thread
            const progress = (data) => {
                if (data.status === 'progress') {
                    self.postMessage({
                        type: 'progress',
                        model: data.file,
                        loaded: data.loaded,
                        total: data.total,
                        percentage: data.progress
                    });
                }
            };

            await getEmbedder(progress);
            self.postMessage({ type: 'status', status: 'ready', model: 'embedding' });

            self.postMessage({ type: 'status', status: 'loading', model: 'llm' });
            await getGenerator(progress);
            self.postMessage({ type: 'status', status: 'ready', model: 'llm' });
            
            self.postMessage({ type: 'status', status: 'all_ready' });
        } 
        
        else if (type === 'embed_chunks') {
            const { chunks } = data;
            const embedder = await getEmbedder();
            
            self.postMessage({ type: 'status', status: 'embedding_start', count: chunks.length });
            
            const embeddings = [];
            for (let i = 0; i < chunks.length; i++) {
                const chunk = chunks[i];
                // Mean pooling and normalization gives us direct cosine similarity by dot product
                const output = await embedder(chunk, { pooling: 'mean', normalize: true });
                const vector = Array.from(output.data);
                embeddings.push(vector);
                
                // Report progress
                self.postMessage({
                    type: 'embedding_progress',
                    current: i + 1,
                    total: chunks.length
                });
            }
            
            self.postMessage({ type: 'embedding_complete', embeddings });
        } 
        
        else if (type === 'embed_query') {
            const { query } = data;
            const embedder = await getEmbedder();
            const output = await embedder(query, { pooling: 'mean', normalize: true });
            const vector = Array.from(output.data);
            
            self.postMessage({ type: 'query_embedding_complete', embedding: vector });
        } 
        
        else if (type === 'generate') {
            const { systemPrompt, query, context, history } = data;
            const generator = await getGenerator();

            // Construct conversation history with the new query and context
            const messages = [
                { role: 'system', content: systemPrompt },
            ];

            // Add history if any
            if (history && history.length > 0) {
                messages.push(...history);
            }

            // Append current context-aware question
            messages.push({
                role: 'user',
                content: `Context information is below.\n---------------------\n${context}\n---------------------\nGiven the context information and not prior knowledge, answer the query.\nQuery: ${query}`
            });

            // Convert chat structure to text using Qwen's specific template
            const prompt = generator.tokenizer.apply_chat_template(messages, {
                tokenize: false,
                add_generation_prompt: true
            });

            // Streamer to capture output tokens in real-time
            const streamer = new SimpleTextStreamer(generator.tokenizer, (token) => {
                self.postMessage({ type: 'token', token });
            });

            // Run text generation
            const output = await generator(prompt, {
                max_new_tokens: 512,
                temperature: 0.2,
                top_p: 0.9,
                do_sample: false, // deterministic answers are better for QA
                streamer
            });

            const responseText = output[0].generated_text.substring(prompt.length);
            self.postMessage({ type: 'generation_complete', text: responseText });
        }
    } catch (error) {
        console.error('Error in worker:', error);
        self.postMessage({ type: 'error', error: error.message });
    }
});
