# Tunisian Revolution RAG System

A question-answering system about the Tunisian Revolution (2010-2011) that supports Arabic, French, and English. The system uses RAG (Retrieval-Augmented Generation) to provide accurate answers based on historical documents.

## Project Overview

This project implements a complete RAG pipeline that:
1. Loads and processes 22 documents about the Tunisian Revolution from multiple sources (Wikipedia, news articles)
2. Converts them into searchable vectors using multilingual embeddings
3. Uses **LM Studio with the Saka-14B model** to generate intelligent answers
4. Supports questions in Arabic, French, and English

**Note:** The `screenshots/` folder contains testing results and the prompts used to develop this project.

## Quick Start Guide

### Prerequisites
- Python 3.10+
- LM Studio (with Saka-14B model loaded)

### Step 1: Install Dependencies

```bash
cd tunisian_rag
pip install -r requirements.txt
```

### Step 2: Start LM Studio

1. Open LM Studio
2. Load the Saka-14B model
3. Start the local server (default port: 1234)

### Step 3: Build the Database

This creates the search index from all documents:

```bash
python scripts/build_vector_db.py
```

Output:
```
[1/5] Loading documents... ✓ Loaded: 22 documents
[2/5] Preprocessing documents... ✓ Cleaned text
[3/5] Chunking documents... ✓ Created 368 chunks  
[4/5] Generating embeddings... ✓ Generated embeddings
[5/5] Storing in vector database... ✓ Stored in ChromaDB
BUILD COMPLETE
```

### Step 4: Chat with the System

```bash
python chat.py
```

Example conversation:
```
You: Who was Mohamed Bouazizi?
Bot: Mohamed Bouazizi was a street vendor in Sidi Bouzid, Tunisia...

You: متى بدأت الثورة؟  
Bot: بدأت الثورة التونسية في 17 ديسمبر 2010...

You: Où la révolution a-t-elle commencé?
Bot: La révolution a commencé à Sidi Bouzid...
```

## System Architecture

```
tunisian_rag/
├── chat.py                 # Main chat interface
├── config/
│   └── config.yaml         # LM Studio & model settings
├── src/
│   ├── data/               # Document loading and cleaning
│   ├── embeddings/         # Text-to-vector conversion
│   ├── vectordb/           # ChromaDB vector storage
│   ├── retrieval/          # Semantic search
│   ├── llm/                # LM Studio integration (Saka-14B)
│   └── pipeline/           # RAG orchestration
├── scripts/
│   ├── build_vector_db.py  # Database builder
│   └── query.py            # Command-line interface
├── screenshots/            # Testing results & prompts
└── revolution_data/        # 22 source documents
```

## Technical Details

### Language Model
- **Model:** Saka-14B (14 billion parameters)
- **Platform:** LM Studio
- **API:** OpenAI-compatible endpoint
- **Response Time:** ~30-40 seconds per query
- **Languages:** Multilingual (Arabic, French, English)

### Embeddings
- **Model:** paraphrase-multilingual-MiniLM-L12-v2
- **Dimension:** 384
- **Framework:** sentence-transformers

### Vector Database
- **Engine:** ChromaDB
- **Distance Metric:** Cosine similarity
- **Storage:** Local persistent storage

### Data Processing
1. **Preprocessing:** Removes Wikipedia markup, cleans Arabic diacritics, normalizes text
2. **Chunking:** Splits into 512-token chunks with 50-token overlap
3. **Embedding:** Converts to 384-dimensional vectors
4. **Retrieval:** Returns top 5 most relevant chunks (similarity > 0.3)

## Configuration

Settings in `config/config.yaml`:

```yaml
llm:
  provider: "lmstudio"
  model_name: "saka-14b-i1"
  base_url: "http://localhost:1234/v1"
  temperature: 0.7
  max_tokens: 512

retrieval:
  top_k: 5
  similarity_threshold: 0.3
```

## Testing & Development

The `screenshots/` folder contains:
- Testing results for different queries
- Prompt engineering iterations
- System performance metrics
- Example outputs in multiple languages

## Troubleshooting

**"No module found" error**
```bash
pip install -r requirements.txt
```

**"Collection not found" error**
```bash
python scripts/build_vector_db.py
```

**"Can't find documents" error**
Make sure `revolution_data/` folder exists with .txt files

## Languages Supported

- English: "When did the revolution start?"
- Arabic: "من هو البوعزيزي؟"
- French: "Quelles étaient les causes?"

## Files Explained

| File | What it does |
|------|-------------|
| `chat.py` | Simple chat interface - start here |
| `src/data/ingestion.py` | Loads documents from files |
| `src/data/preprocessing.py` | Cleans and normalizes text |
| `src/data/chunking.py` | Splits text into chunks |
| `src/embeddings/embed.py` | Creates vector embeddings |
| `src/vectordb/chromadb_store.py` | Stores and searches vectors |
| `src/retrieval/retriever.py` | Finds relevant documents |
| `src/pipeline/rag_pipeline.py` | Main pipeline that connects everything |
