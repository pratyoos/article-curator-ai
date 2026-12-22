# Article Curator AI

An intelligent article curation system that uses Retrieval-Augmented Generation (RAG) to search and retrieve relevant articles from multiple sources including Wikipedia and The Guardian.

## Project Overview

This project consists of two main components:

### 1. Web Contents Module (`webcontents/`)
A web scraping system built with **Scrapy** that crawls and collects articles from:
- **Wikipedia**: Multiple categories including History, Science, Philosophy, Linguistics, and Mathematics
- **The Guardian**: News articles from different time periods

### 2. RAG Pipeline Module (`RAG_pipeline/`)
A Retrieval-Augmented Generation pipeline that:
- **Chunks Documents**: Splits articles into manageable chunks using `RecursiveCharacterTextSplitter`
- **Generates Embeddings**: Creates embeddings using the INSTRUCTOR model for semantic search
- **Vector Storage**: Stores embeddings in a FAISS index for fast similarity search
- **Query Processing**: Processes user queries and retrieves relevant articles using OpenAI

## Features

- 🕷️ **Web Scraping**: Automated crawling of Wikipedia categories and news articles
- 🔍 **Semantic Search**: Intelligent retrieval using embedding-based similarity
- 📚 **Multi-source**: Aggregates content from multiple reliable sources
- ⚡ **Fast Retrieval**: FAISS-powered vector database for efficient search
- 🤖 **RAG Integration**: Uses OpenAI for intelligent query understanding and response generation
- 🌐 **FastAPI Backend**: RESTful API for programmatic access to the RAG system
- 💬 **Chatbot UI**: Interactive web-based chatbot interface built with Gradio

## API and UI

### FastAPI Backend
The project includes a FastAPI backend for easy integration:

```bash
python backend.py
```

**API Endpoints**:
- `GET /` - Health check
- `POST /query` - Query the RAG system

### Chatbot Interface
Interactive chatbot UI:

```bash
python frontend.py
```

Access at: http://localhost:7860

### Run Both Services
```bash
./run_services.sh
```

## Installation

### Prerequisites
- Python 3.8 or higher
- pip or conda

### Setup

1. **Clone or download the repository**
   ```bash
   cd article_curator_ai
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up OpenAI API key**
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```
   Or create a `.env` file:
   ```
   OPENAI_API_KEY=your-api-key-here
   ```

## Project Structure

```
article_curator_ai/
├── webcontents/                    # Web scraping module
│   ├── webcontents/
│   │   ├── spiders/               # Scrapy spiders for different sources
│   │   │   ├── wikipedia.py
│   │   │   ├── wikipedia_history.py
│   │   │   ├── wikipedia_science.py
│   │   │   ├── wikipedia_philosophy.py
│   │   │   ├── wikipedia_linguistics.py
│   │   │   ├── wikipedia_mathematics.py
│   │   │   ├── theguardian.py
│   │   │   └── ...
│   │   ├── settings.py
│   │   ├── pipelines.py
│   │   ├── middlewares.py
│   │   └── items.py
│   ├── preprocessing.py           # Data preprocessing utilities
│   ├── test.py
│   └── scrapy.cfg
│
├── RAG_pipeline/                   # RAG pipeline module
│   ├── documents.py               # Document loading and preparation
│   ├── chunking.py                # Text chunking logic
│   ├── embeddings.py              # Embedding generation
│   ├── vector_db.py               # Vector database management
│   ├── query_testing.py           # Query testing and retrieval
│   └── vector_db.index            # FAISS index (generated)
│
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
└── README.md                      # This file
```

## Usage

### Web Scraping

To run the web scrapers and collect articles:

```bash
cd webcontents

# Run a specific spider
scrapy crawl wikipedia_science

# Run all Wikipedia spiders
scrapy crawl wikipedia_history
scrapy crawl wikipedia_linguistics
scrapy crawl wikipedia_mathematics
scrapy crawl wikipedia_philosophy
scrapy crawl wikipedia_science

# Run The Guardian spider
scrapy crawl theguardian
```

Articles will be saved as JSON files in the `webcontents/` directory.

### Data Preprocessing

Process collected articles:

```bash
cd webcontents
python preprocessing.py
```

### Building the RAG Pipeline

1. **Generate embeddings and create the vector database**:
   ```bash
   cd RAG_pipeline
   python embeddings.py
   python vector_db.py
   ```

2. **Test queries**:
   ```bash
   python query_testing.py
   ```

The system will retrieve relevant articles and generate responses using OpenAI.

## Configuration

### Chunking Parameters
Edit `RAG_pipeline/chunking.py` to adjust:
- `chunk_size`: Size of each text chunk (default: 500)
- `chunk_overlap`: Overlap between chunks (default: 100)

### Scrapy Settings
Edit `webcontents/webcontents/settings.py`:
- `CONCURRENT_REQUESTS_PER_DOMAIN`: Control crawl speed
- `DOWNLOAD_DELAY`: Delay between requests
- `ROBOTSTXT_OBEY`: Respect robots.txt

## API Keys and Environment Variables

Create a `.env` file in the root directory:

```env
OPENAI_API_KEY=your-api-key-here
```

Load it in your Python code:
```python
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
```

## Dependencies

- **scrapy**: Web scraping framework
- **langchain-core**: LLM and document processing utilities
- **langchain-text-splitters**: Document chunking
- **InstructorEmbedding**: Embedding generation using INSTRUCTOR model
- **faiss-cpu**: Vector similarity search
- **openai**: OpenAI API client
- **numpy**: Numerical computing
- **sentence-transformers**: Pre-trained embedding models

## Data Sources

- **Wikipedia**: Articles from History, Science, Philosophy, Linguistics, and Mathematics categories
- **The Guardian**: News articles from multiple time periods

## Troubleshooting

### Connection Issues
- Check your internet connection
- Verify ROBOTSTXT_OBEY settings in Scrapy config
- Increase DOWNLOAD_DELAY if rate-limited

### Embedding Issues
- Ensure InstructorEmbedding model is properly installed
- Check CUDA availability if using GPU acceleration
- Verify sufficient system memory for large batches

### Vector Database Issues
- Ensure vector_db.index exists before query testing
- Check that all documents were properly chunked
- Verify embeddings.py completed successfully

## Contributing

1. Create a feature branch (`git checkout -b feature/YourFeature`)
2. Commit changes (`git commit -m 'Add YourFeature'`)
3. Push to branch (`git push origin feature/YourFeature`)
4. Open a Pull Request

## License

This project is provided as-is for educational and research purposes.

## Contact

For questions or issues, please open an issue in the repository.
