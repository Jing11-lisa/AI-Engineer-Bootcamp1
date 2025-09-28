# LocalRAG - Local Document Question Answering System

LocalRAG is a powerful local document question-answering system that combines Retrieval-Augmented Generation (RAG) with FAISS vector store and OpenAI embeddings. It provides an intuitive interface for document ingestion, storage, and intelligent querying.

## Features

- Document ingestion (PDF and DOCX support)
- Vector storage using FAISS
- OpenAI embeddings for document processing
- Interactive chat interface with Streamlit
- FastAPI backend for efficient processing
- Feedback collection system
- Configurable document chunking and retrieval

## Prerequisites

- Python 3.10 or higher

## Installation

1. Using shell scripts (Unix-like systems):
   ```bash
   # Build the Docker image
   ./build.sh

   # Run the container
   ./start.sh
   ```

2. Or manually:
   ```bash
   # Build the Docker image
   docker build -t localrag .

   # Run the container
   docker run -d \
     -p 8000:8000 \
   ```

## Configuration

The system is configured through `config.yaml`, which includes:

- Path configurations for various components
- FAISS similarity search parameters
- Text splitting parameters
- Model parameters

## Usage

1. Start the FastAPI backend:
   ```bash
   uvicorn main:app --reload
   ```

2. Launch the Streamlit interface:
   ```bash
   streamlit run app.py
   ```

3. Access the web interface at `http://localhost:8501`

### Document Upload

1. Use the file uploader in the web interface
2. Supported formats: PDF, DOCX
3. Documents are automatically processed and indexed

### Querying Documents

1. Enter your question in the chat interface
2. The system will retrieve relevant context and provide an answer
3. View source documents used for the response

## Project Structure

- `main.py`: FastAPI backend implementation
- `app.py`: Streamlit frontend interface
- `config.yaml`: System configuration
- `.env`: Environment variables for API keys
- `prompt.yaml`: Prompt templates
- `document_faiss/`: Vector store for documents
- `feedback_faiss/`: Vector store for feedback

## Dependencies

Key dependencies include:
- fastapi
- streamlit
- langchain
- faiss-cpu
- openai
- pypdf
- docx2txt

For a complete list, see `requirements.txt`.

## Error Handling

The system includes comprehensive error handling and logging:
- Rotating log files (max 5MB, 3 backups)
- Detailed logging of operations
- User-friendly error messages in the interface

## Security Notes

- API keys should be stored in environment variables
- The system runs locally for data privacy
- Document processing is done on your local machine