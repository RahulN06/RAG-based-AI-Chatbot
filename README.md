# Agentic AI RAG Chatbot

## 1. Project Overview

The **Agentic AI RAG Chatbot** is a Retrieval-Augmented Generation (RAG) conversational system built using Python, LangGraph, Pinecone, HuggingFace Embeddings, Groq LLM, and Streamlit. The application ingests the **Agentic AI eBook** PDF, processes and chunks the document text, generates vector embeddings, stores them in a Pinecone vector index, and performs semantic retrieval to answer user questions strictly based on the provided document.

## 2. Objective

This project was built as part of the **AI Engineer Intern** interview assignment for **Appening Infotech**. The primary objective is to implement an intelligent, context-bounded RAG application that retrieves information from a domain-specific PDF document and provides accurate answers along with the retrieved source context chunks and a similarity confidence score, strictly preventing hallucinations or out-of-document responses.

## 3. Features

- **PDF Document Ingestion**: Parsing of PDF documentation (`Ebook-Agentic-AI.pdf`) using `PyPDFLoader`.
- **Text Chunking**: Recursive character text splitting using `RecursiveCharacterTextSplitter` with a chunk size of 500 characters and an overlap of 50 characters.
- **Vector Embedding Generation**: Dense vector representation using HuggingFace's `BAAI/bge-large-en-v1.5` model.
- **Vector Database Storage**: Storing and querying vector embeddings in Pinecone for fast similarity search.
- **LangGraph Workflow**: State orchestration powered by a LangGraph `StateGraph` node execution graph.
- **Strict Context-Bounded QA**: Response generation using Groq's `llama-3.1-8b-instant` LLM restricted strictly to retrieved context.
- **Confidence Score Calculation**: Average similarity score computation across retrieved context chunks.
- **Streamlit Web Interface**: Clean interactive chat UI displaying answers, confidence scores, and collapsible retrieved context chunks.
- **CLI Interface**: Command-line interactive chat script (`app.py`) for terminal usage.

## 4. Technologies Used

- **Python**: Core programming language
- **LangChain & LangGraph**: RAG framework and graph-based workflow execution
- **Pinecone**: Cloud vector database
- **HuggingFace Embeddings**: `BAAI/bge-large-en-v1.5` text embedding model
- **Groq LLM**: `llama-3.1-8b-instant` model for rapid text generation
- **Streamlit**: Web frontend framework
- **PyPDF**: PDF document loader (`langchain_community.document_loaders.PyPDFLoader`)
- **python-dotenv**: Environment configuration management

## 5. Project Architecture

```
+-------------------------------------------------------------------+
|                        1. Ingestion Phase                         |
|                                                                   |
| [ PDF Document ] ---> [ PyPDFLoader ] ---> [ Text Chunker ]       |
|                                                    |              |
|                                                    v              |
| [ Pinecone Index ] <--- [ Embeddings ] <--- [ BAAI/bge-large ]    |
+-------------------------------------------------------------------+

+-------------------------------------------------------------------+
|                        2. Query & RAG Phase                       |
|                                                                   |
| [ User Input Query ]                                              |
|       |                                                           |
|       v                                                           |
| [ Streamlit UI / CLI ]                                            |
|       |                                                           |
|       v                                                           |
| [ LangGraph StateGraph ]                                          |
|       |                                                           |
|       v                                                           |
| [ Query Embedder ] (BAAI/bge-large-en-v1.5)                       |
|       |                                                           |
|       v                                                           |
| [ Pinecone Vector Search ] (Top 5 Chunks + Similarity Scores)     |
|       |                                                           |
|       v                                                           |
| [ Context & Prompt Assembly ]                                     |
|       |                                                           |
|       v                                                           |
| [ Groq LLM ] (llama-3.1-8b-instant)                               |
|       |                                                           |
|       v                                                           |
| [ Final Response ] ---> Answer + Confidence Score + Context Chunks|
+-------------------------------------------------------------------+
```

## 6. Project Folder Structure

```
Rag-Chatbot/
│
├── data/
│   └── Ebook-Agentic-AI.pdf     # Source PDF document
├── .env.example                 # Example environment variables template
├── .gitignore                   # Git ignore rules (.env, venv, cache)
├── app.py                       # Command line interface application
├── chat.py                      # Retrieval & LLM response logic
├── config.py                    # Environment variable loader
├── graph.py                     # LangGraph workflow pipeline
├── ingest.py                    # PDF loading, chunking, and Pinecone vector indexing
├── requirements.txt             # Python project dependencies
├── sample_queries.txt           # Pre-defined query list
└── streamlit_app.py             # Streamlit web application frontend
```

## 7. Installation

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/RahulN06/RAG-based-AI-Chatbot.git
   cd RAG-based-AI-Chatbot
   ```

2. **Create a Virtual Environment**:
   ```bash
   python -m venv venv
   ```

3. **Activate the Virtual Environment**:
   - On Windows:
     ```bash
     venv\Scripts\activate
     ```
   - On macOS/Linux:
     ```bash
     source venv/bin/activate
     ```

4. **Install Required Packages**:
   ```bash
   pip install -r requirements.txt
   ```

## 8. Environment Variables (.env)

Create a `.env` file in the root directory of the project with the following configuration:

```env
GROQ_API_KEY=your_groq_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX=your_pinecone_index_name_here
```

> **Important**: Never commit your `.env` file to version control. An example template is provided in `.env.example`.

## 9. How to Run the Project

### Step 1: Document Ingestion
Run the ingestion script to process `data/Ebook-Agentic-AI.pdf`, generate embeddings using HuggingFace BAAI/bge-large-en-v1.5, and populate your Pinecone index:

```bash
python ingest.py
```

### Step 2: Run Streamlit Web UI
To launch the Streamlit chat application:

```bash
streamlit run streamlit_app.py
```

Access the interface in your browser at `http://localhost:8501`.

### Step 3: Run Command Line Interface (CLI)
To run the interactive terminal-based chat interface:

```bash
python app.py
```

## 10. Sample Queries

Here are sample queries based on the Agentic AI eBook:

1. **What is Agentic AI?**
2. **Explain AI agents architecture.**
3. **How do autonomous agents work?**
4. **What are the components of Agentic AI systems?**
5. **Explain planning and reasoning in AI agents.**
6. **Explain decision making in autonomous systems.**

## 11. Expected Output

For every user query, the system provides three structured output sections in the Streamlit UI and CLI:

1. **Final Answer**: Precise answer generated by the Groq LLM (`llama-3.1-8b-instant`) based strictly on retrieved context.
2. **Confidence Score**: Numerical value representing the average similarity score across the top-5 retrieved chunks.
3. **Retrieved Context Chunks**: Collapsible view of the exact text segments fetched from Pinecone.

### Real Sample Execution Output (Streamlit UI)

**Input Question:**
> *Explain decision making in autonomous systems.*

**1. Answer:**
> According to the provided context, each layer of the agentic AI system enables it to act autonomously, adapt, and learn. Together, they help these systems make decisions, learn from experience, and interact with their environment effectively.
>
> Additionally, the context mentions that techniques such as supervised learning, reinforcement learning, and unsupervised learning are employed to refine the system's performance and improve its decision-making capabilities over time.
>
> It also mentions that Explainable AI Decisions are a part of the core components of agentic AI, implying that decision making in autonomous systems is a key aspect of agentic AI.

**2. Confidence Score:**
> `0.73`

**3. Retrieved Context (Top 5 Chunks):**
- **Chunk 1**:
  > Agentic AI An Executive's Guide to In depth Understanding of Agentic AI
- **Chunk 2**:
  > Human Oversight Establishing Rigorous Benchmarks Explainable AI Decisions Exhaustive Validation and Testing Procedures Ensuring Comprehensive Data Management Practices 39 AGENTIC AI FOR EXECUTIVES
- **Chunk 3**:
  > In this section, we explore the core components of agentic AI, explaining how they work together to enable autonomous decision making and action, on what they are classified. How do agents perceive and interact with their environment? What drives their decisions? How can they adapt and learn over time? Here we cover the following topics: ◆ The Building Blocks of Agentic AI ◆ Key Components: Perception, Reasoning, Planning, Learning,
- **Chunk 4**:
  > Preface Artificial intelligence has transitioned from standalone tools to interconnected systems capable of autonomous decision making. Agentic AI provides a practical framework for leveraging these systems, enabling organizations to drive greater efficiency and precision in their operations and innovations. This book arrives at a pivotal moment, offering clarity and actionable guidance as businesses address the challenges and opportunities of AI
- **Chunk 5**:
  > Techniques such as supervised learning, reinforcement learning, and unsupervised learning are employed to refine the system's performance and improve its decision making capabilities over time. Each layer enables agentic AI systems to act autonomously, adapt, and learn. Together, they help these systems make decisions, learn from experience, and interact with their environment effectively. 26 AGENTIC AI FOR EXECUTIVES

### Out-of-Context Handling
If a query asks about topics outside the provided document, the chatbot responds:
`"I could not find this information in the document."`

## 12. Deliverables Covered

- [x] **RAG-based AI Chatbot in Python**: Implemented end-to-end RAG architecture.
- [x] **LangGraph Integration**: State management via `StateGraph`.
- [x] **Pinecone Vector Database**: High-performance vector retrieval.
- [x] **Text Embeddings**: Generated using HuggingFace `BAAI/bge-large-en-v1.5`.
- [x] **Strict Document Scope**: Prompt-engineered to answer solely from the eBook context.
- [x] **PDF Ingestion & Chunking**: `PyPDFLoader` + `RecursiveCharacterTextSplitter`.
- [x] **LLM Integration**: Fast inference via Groq `llama-3.1-8b-instant`.
- [x] **Streamlit UI**: Complete user interface showing Answer, Retrieved Context, and Confidence Score.
- [x] **CLI Interface**: Interactive terminal interface (`app.py`).

## 13. Future Improvements

- **Multi-Document Upload**: Enable dynamic PDF uploading and indexing directly within the Streamlit UI.
- **Hybrid Search**: Combine dense vector retrieval with sparse keyword search (BM25) for enhanced precision.
- **Re-Ranking Stage**: Incorporate a re-ranker model (e.g., BGE-Reranker) to optimize top chunk selection before LLM prompt assembly.
- **Multi-Turn Conversation Memory**: Integrate LangGraph checkpointer memory for persistent multi-turn conversational context.

## 14. Author

**Rahul N**  
AI Engineer Intern Candidate  
Assignment Submission for Appening Infotech
