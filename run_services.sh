#!/bin/bash
# Script to run both FastAPI backend and Frontend services

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

echo "=================================================="
echo "Starting Article Curator AI Services"
echo "=================================================="

# Check Python environment
if [ -d "venv" ]; then
    source venv/bin/activate
elif [ -d ".venv" ]; then
    source .venv/bin/activate
fi

# Detect python executable
PYTHON_CMD="python3"
if command -v python &> /dev/null; then
    PYTHON_CMD="python"
fi

# 1. Start backend service
echo "Starting FastAPI backend on port 8000..."
$PYTHON_CMD backend.py &
BACKEND_PID=$!

# Wait for backend to initialize
sleep 3

# 2. Start frontend if npm / pnpm is installed
FRONTEND_PID=""
if [ -d "frontend" ]; then
    cd frontend
    if command -v pnpm &> /dev/null; then
        echo "Starting React frontend with pnpm on port 5173..."
        pnpm dev &
        FRONTEND_PID=$!
    elif command -v npm &> /dev/null; then
        echo "Starting React frontend with npm on port 5173..."
        npm run dev &
        FRONTEND_PID=$!
    else
        echo "Node package manager not found. Frontend can be run via: cd frontend && npm run dev"
    fi
    cd "$SCRIPT_DIR"
fi

echo ""
echo "Services running:"
echo "  - Backend API: http://localhost:8000"
echo "  - API Docs   : http://localhost:8000/docs"
if [ -n "$FRONTEND_PID" ]; then
    echo "  - Web UI     : http://localhost:5173"
fi
echo ""
echo "Press Ctrl+C to stop services."

cleanup() {
    echo ""
    echo "Stopping services..."
    kill "$BACKEND_PID" 2>/dev/null || true
    if [ -n "$FRONTEND_PID" ]; then
        kill "$FRONTEND_PID" 2>/dev/null || true
    fi
    exit 0
}

trap cleanup INT TERM
wait
