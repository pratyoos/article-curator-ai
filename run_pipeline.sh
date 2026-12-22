#!/bin/bash
# Article Curator AI: Shell Pipeline Runner
# Orchestrates pipeline execution across scraping, preprocessing, chunking, embedding, indexing, and queries.

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Text styles
BLUE='\033[0;34m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

print_header() {
    echo -e "\n${BLUE}==================================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}==================================================${NC}\n"
}

print_success() {
    echo -e "${GREEN}[OK] $1${NC}"
}

print_info() {
    echo -e "${YELLOW}>> $1${NC}"
}

print_error() {
    echo -e "${RED}[ERROR] $1${NC}"
}

# Resolve python
PYTHON_CMD="python3"
if command -v python &> /dev/null; then
    PYTHON_CMD="python"
fi

# Detect virtualenv if present
if [ -d "venv" ]; then
    source venv/bin/activate
elif [ -d ".venv" ]; then
    source .venv/bin/activate
fi

run_scraping() {
    print_header "Stage 1: Web Scraping with Scrapy"
    cd "$SCRIPT_DIR/webcontents"
    
    spiders=("wikipedia_history" "wikipedia_science" "wikipedia_philosophy" "wikipedia_linguistics" "wikipedia_mathematics" "theguardian")
    for s in "${spiders[@]}"; do
        print_info "Scraping: $s"
        scrapy crawl "$s" || print_info "Spider $s completed or timed out"
    done
    cd "$SCRIPT_DIR"
    print_success "Web scraping stage completed"
}

run_preprocessing() {
    print_header "Stage 2: Data Preprocessing"
    cd "$SCRIPT_DIR/webcontents"
    $PYTHON_CMD preprocessing.py
    cd "$SCRIPT_DIR"
    print_success "Preprocessing completed"
}

run_chunking() {
    print_header "Stage 3: Document Chunking"
    cd "$SCRIPT_DIR/RAG_pipeline"
    $PYTHON_CMD chunking.py
    cd "$SCRIPT_DIR"
    print_success "Chunking completed"
}

run_embeddings() {
    print_header "Stage 4: Embedding Generation"
    cd "$SCRIPT_DIR/RAG_pipeline"
    $PYTHON_CMD embeddings.py
    cd "$SCRIPT_DIR"
    print_success "Embeddings generated"
}

run_vectordb() {
    print_header "Stage 5: Vector Index Construction"
    cd "$SCRIPT_DIR/RAG_pipeline"
    $PYTHON_CMD vector_db.py
    cd "$SCRIPT_DIR"
    print_success "Vector database constructed"
}

run_query() {
    print_header "Stage 6: Query Verification"
    cd "$SCRIPT_DIR/RAG_pipeline"
    $PYTHON_CMD query_testing.py "$1"
    cd "$SCRIPT_DIR"
    print_success "Query verification completed"
}

run_full() {
    run_preprocessing
    run_chunking
    run_embeddings
    run_vectordb
    run_query "What are the ores of iron and their properties"
    print_success "Full pipeline execution completed successfully"
}

# Menu
show_menu() {
    echo ""
    print_header "Article Curator AI: Pipeline Shell Menu"
    echo "1. Run full pipeline (preprocess -> chunk -> embed -> vectordb -> query)"
    echo "2. Run web scraping (Scrapy)"
    echo "3. Run data preprocessing"
    echo "4. Run document chunking"
    echo "5. Generate embeddings"
    echo "6. Build vector database"
    echo "7. Run query verification"
    echo "8. Exit"
    echo ""
    read -p "Select option (1-8): " choice

    case $choice in
        1) run_full ;;
        2) run_scraping ;;
        3) run_preprocessing ;;
        4) run_chunking ;;
        5) run_embeddings ;;
        6) run_vectordb ;;
        7) read -p "Enter query (or enter for default): " q; run_query "$q" ;;
        8) exit 0 ;;
        *) print_error "Invalid option" ;;
    esac
}

if [ $# -eq 0 ]; then
    show_menu
else
    case $1 in
        full) run_full ;;
        scrape) run_scraping ;;
        preprocess) run_preprocessing ;;
        chunk) run_chunking ;;
        embed) run_embeddings ;;
        vectordb) run_vectordb ;;
        query) run_query "$2" ;;
        *) print_error "Unknown argument: $1. Use: full, scrape, preprocess, chunk, embed, vectordb, query" ;;
    esac
fi
