# Running the Article Curator AI Codebase

Complete guide for executing the entire RAG pipeline with MPS acceleration on Apple Silicon.

## Quick Start

### Option 1: Python (Recommended - Cross-Platform)

```bash
# Interactive menu
python3 run_pipeline.py

# Or run specific stages
python3 run_pipeline.py full      # Run entire pipeline
python3 run_pipeline.py scrape    # Web scraping only
python3 run_pipeline.py preprocess # Data preprocessing
python3 run_pipeline.py chunk     # Document chunking
python3 run_pipeline.py embed     # Generate embeddings (with MPS)
python3 run_pipeline.py vectordb  # Build vector database
python3 run_pipeline.py query     # Test queries (with MPS)
```

### Option 2: Bash Script (macOS/Linux)

```bash
chmod +x run_pipeline.sh
./run_pipeline.sh
```

---

## Detailed Pipeline Stages

### Stage 1: Web Scraping
Collects articles from Wikipedia and The Guardian

```bash
cd webcontents

# Scrape Wikipedia categories
scrapy crawl wikipedia_history
scrapy crawl wikipedia_science
scrapy crawl wikipedia_philosophy
scrapy crawl wikipedia_linguistics
scrapy crawl wikipedia_mathematics

# Scrape news articles
scrapy crawl theguardian
```

**Output**: JSON files in `webcontents/` directory

---

### Stage 2: Data Preprocessing
Cleans and organizes collected data

```bash
cd webcontents
python3 preprocessing.py
```

**Output**: Cleaned JSON files (`*_cleaned.json`)

---

### Stage 3: Document Chunking
Splits documents into semantic chunks for embedding

```bash
cd RAG_pipeline
python3 chunking.py
```

**Features**:
- Chunk size: 500 tokens
- Chunk overlap: 100 tokens
- Uses RecursiveCharacterTextSplitter

**Output**: `all_chunks` object with chunked documents

---

### Stage 4: Generate Embeddings (MPS Accelerated ⚡)
Creates semantic embeddings using INSTRUCTOR model with Apple Silicon GPU

```bash
cd RAG_pipeline
python3 embeddings.py
```

**MPS Acceleration**:
- Automatically detects Apple Metal Performance Shaders
- Falls back to CPU if MPS unavailable
- Model: `hkunlp/instructor-base`
- Batch size: 256 for optimal performance

**Output**: Embedding vectors saved to vectors

---

### Stage 5: Build Vector Database
Creates FAISS index for fast similarity search

```bash
cd RAG_pipeline
python3 vector_db.py
```

**Features**:
- FAISS index storage
- Chunk serialization (pickle)
- Optimized for cosine similarity

**Output**: 
- `vector_db.index` - FAISS index
- `chunks.pkl` - Serialized document chunks

---

### Stage 6: Query Testing (MPS Accelerated ⚡)
Tests RAG pipeline with sample queries

```bash
cd RAG_pipeline
python3 query_testing.py
```

**MPS Acceleration**:
- Uses MPS for embedding generation
- Falls back to CPU if unavailable
- Displays retrieved documents and similarity scores

**Example Query**: "Say something about Donald Trump and his presidency"

**Output**: 
- Retrieved relevant chunks
- Context prepared for LLM
- Ready for OpenAI integration

---

## Full Pipeline Execution

### Using Python Orchestrator (Recommended)

```bash
# Run everything with interactive menu
python3 run_pipeline.py

# Or run full pipeline automatically
python3 run_pipeline.py full
```

### Using Bash Script

```bash
chmod +x run_pipeline.sh
./run_pipeline.sh

# Select option 1 for full pipeline
```

---

## API and UI

### FastAPI Backend
The project now includes a FastAPI backend for programmatic access to the RAG system.

```bash
# Install additional dependencies
pip install -r requirements.txt

# Run the backend server
python3 backend.py
```

**API Endpoints**:
- `GET /` - Health check
- `POST /query` - Query the RAG system
  - Body: `{"question": "your question", "k": 10}`

**Example Request**:
```bash
curl -X POST "http://localhost:8001/query" \
     -H "Content-Type: application/json" \
     -d '{"question": "What are the ores of iron?", "k": 5}'
```

### Chatbot UI
Interactive chatbot interface built with Gradio.

```bash
# Run the chatbot UI (requires backend running)
python3 frontend.py
```

**Features**:
- Chatbot-style interface
- Real-time querying of the RAG system
- Web-based UI accessible at http://localhost:7860

### Running Both Services

```bash
# Terminal 1: Start backend
python3 backend.py

# Terminal 2: Start frontend
python3 frontend.py
```

---

## Environment Configuration

### Python Dependencies
```bash
pip install -r requirements.txt
```

### Key Dependencies with MPS Support
- **torch**: PyTorch with MPS backend
- **sentence-transformers**: For INSTRUCTOR embeddings
- **faiss-cpu**: Vector similarity search
- **scrapy**: Web scraping framework
- **langchain**: Document processing
- **openai**: LLM integration

### OpenAI API Setup

Create `.env` file in root directory:
```env
OPENAI_API_KEY=your-api-key-here
```

Or export as environment variable:
```bash
export OPENAI_API_KEY="your-api-key-here"
```

---

## MPS Acceleration Details

### What is MPS?
Metal Performance Shaders - Apple's GPU acceleration framework for Apple Silicon Macs

### Affected Stages
1. **Embedding Generation** (Stage 4): ~3-5x faster
2. **Query Embedding** (Stage 6): ~3-5x faster

### Automatic Detection
Both `embeddings.py` and `query_testing.py` automatically:
- Detect MPS availability
- Load model to GPU
- Fall back to CPU gracefully

### Manual Force CPU
```python
# If you want to force CPU usage
device = "cpu"
model.to(device)
```

---

## Troubleshooting

### MPS Not Detected
```
✗ MPS not available, falling back to CPU
```

**Solution**: Update PyTorch
```bash
pip install --upgrade torch
```

### Memory Issues During Embedding
Reduce batch size in `embeddings.py`:
```python
batch_size = 128  # Default: 256
```

### Scrapy Connection Timeout
Increase download delay in `webcontents/webcontents/settings.py`:
```python
DOWNLOAD_DELAY = 2  # Default: 1
```

### FAISS Index Not Found
Ensure you've completed Stage 5 first:
```bash
cd RAG_pipeline
python3 vector_db.py
```

### Missing Chunks File
If `chunks.pkl` is missing, regenerate:
```bash
cd RAG_pipeline
python3 vector_db.py  # Creates both index and pickle
```

---

## Performance Optimization

### MPS Performance Tips
1. **Larger batch sizes** = Better GPU utilization
2. **Monitor**: Check "GPU Wrangler" in Activity Monitor
3. **Thermal management**: Ensure adequate cooling for sustained performance

### Scrapy Optimization
```python
# In settings.py
CONCURRENT_REQUESTS_PER_DOMAIN = 1  # Current (polite)
DOWNLOAD_DELAY = 1
AUTOTHROTTLE_ENABLED = True
```

### Embedding Optimization
- Batch size: 256 (good balance)
- Model cache: Auto-cached in `~/.cache/huggingface`
- Vector dtype: float32 (precise, sufficient)

---

## Workflow Examples

### Quick Test (10 minutes)
```bash
python3 run_pipeline.py query
# Tests pre-existing vector database
```

### New Data Build (30-45 minutes)
```bash
python3 run_pipeline.py full
# Complete: scrape → process → chunk → embed → query
```

### Update Data Only (15-20 minutes)
```bash
python3 run_pipeline.py scrape
python3 run_pipeline.py preprocess
python3 run_pipeline.py chunk
python3 run_pipeline.py embed
```

---

## Monitoring Progress

### Python Orchestrator Output
Shows colored status messages:
- ✓ (Green) = Success
- ✗ (Red) = Error
- → (Yellow) = Info
- [Step N] = Current stage

### File Size Monitoring
```bash
ls -lh RAG_pipeline/vector_db.index  # Size increases with data
ls -lh RAG_pipeline/chunks.pkl
```

### Process Monitoring
```bash
# Monitor GPU usage (MPS)
system_profiler SPGPUDataType | grep -i performance
```

---

## Next Steps After Pipeline

1. **Integrate OpenAI**: Add API calls in `query_testing.py`
2. **Web Interface**: Build Flask/FastAPI endpoint
3. **Custom Queries**: Modify query in `query_testing.py`
4. **Data Updates**: Re-run scraping periodically
5. **Model Fine-tuning**: Train custom embeddings on domain data

---

## Support

For issues:
1. Check logs in terminal output
2. Verify all prerequisites installed
3. Ensure proper file paths
4. Check available disk space (~5-10GB recommended)
5. Verify OpenAI API key if using LLM integration

---

## Summary Commands

```bash
# Setup
pip install -r requirements.txt

# Run everything
python3 run_pipeline.py full

# Individual stages
cd webcontents && scrapy crawl wikipedia_science
cd webcontents && python3 preprocessing.py
cd RAG_pipeline && python3 chunking.py
cd RAG_pipeline && python3 embeddings.py  # With MPS
cd RAG_pipeline && python3 vector_db.py
cd RAG_pipeline && python3 query_testing.py  # With MPS

# Interactive menu
python3 run_pipeline.py
```
