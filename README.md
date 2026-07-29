# Enterprise-Knowledge-Intelligence-Platform
An AI-powered Enterprise Knowledge Management Platform built with Retrieval-Augmented Generation (RAG) that enables organizations to search, analyze, and interact with enterprise documents using natural language.

The platform supports Arabic and English, allowing users to upload PDFs, Word documents, Excel sheets, CSV files, and scanned images, then ask questions and receive grounded answers with source references.

## Features
- Upload enterprise documents
- Arabic & English support
- Semantic Search
- AI-powered Question Answering
- Retrieval-Augmented Generation (RAG)
- OCR for scanned images
- Knowledge Base Dashboard
- Chat Interface
- Source Citation
- SQLite Metadata Storage
- FAISS Vector Database

## Supported Documents
- PDF
- DOCX
- XLSX
- CSV
- PNG
- JPG
- JPEG

## System Architecture
```
User
 │
 ▼
Upload Documents
 │
 ▼
Document Loader
 │
 ▼
OCR / Text Extraction
 │
 ▼
Document Processing
 │
 ├── Cleaning
 ├── Chunking
 ├── Language Detection
 └── Metadata Extraction
 │
 ▼
BAAI/bge-m3 Embeddings
 │
 ▼
FAISS Vector Store
 │
 ▼
Semantic Retrieval
 │
 ▼
Mistral-7B-Instruct-v0.3
 │
 ▼
Answer + Sources 
```
## Tech Stack
| Category | Technology |
|----------|------------|
| Language	| Python |  
| Framework | LangChain |  
| LLM |	Mistral-7B-Instruct-v0.3 |  
| Embeddings | BAAI/bge-m3 |  
| Vector Database |	FAISS |  
| Metadata | SQLite |  
| OCR	| EasyOCR |  
| Dashboard |	Streamlit |  
| Notebook | Kaggle |  
| Data Processing |	Pandas, PyMuPDF, python-docx |  

## Running on Kaggle
- Enable GPU from
- Install the dependencies:
```
!pip install -r requirements.txt
```
- Run all notebook cells.
- (Optional) Launch the Streamlit dashboard using the notebook.

## Multilingual Support

The platform supports both Arabic and English through multilingual embeddings (BAAI/bge-m3) and the Mistral-7B-Instruct-v0.3 language model.

Users can:

- Upload Arabic documents
- Upload English documents
- Ask questions in Arabic
- Ask questions in English
- Retrieve information across both languages
