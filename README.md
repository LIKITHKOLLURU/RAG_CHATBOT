# 🤖 RAG-Based Intelligent Chatbot

## 📌 Project Overview

The RAG-Based Intelligent Chatbot is an AI-powered application that uses Retrieval-Augmented Generation (RAG) to provide context-aware and relevant responses based on uploaded PDF documents.

The system combines document processing, semantic search, vector embeddings, and Large Language Models (LLMs) to retrieve relevant information from a knowledge base and generate meaningful answers.

Unlike traditional chatbots that rely only on pre-trained knowledge, this application retrieves relevant document content before generating responses, helping users obtain information grounded in their uploaded documents.

## 🎯 Project Objectives

- Build an intelligent chatbot capable of answering questions from PDF documents.
- Extract and process information from unstructured documents.
- Generate semantic embeddings for document chunks.
- Retrieve relevant information using vector similarity search.
- Integrate Google Gemini for context-aware response generation.
- Provide an interactive conversational interface.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive chatbot interface |
| LangChain | RAG pipeline orchestration |
| PyPDF | PDF document loading and text extraction |
| Sentence Transformers | Text embedding generation |
| FAISS | Vector storage and similarity search |
| Google Gemini API | LLM-based response generation |
| Python-dotenv | Environment variable management |

## 🧠 System Architecture

The application follows a Retrieval-Augmented Generation workflow:

1. **Document Loading:** Extract text from PDF documents using PyPDF.
2. **Text Chunking:** Split extracted text into smaller chunks using LangChain text splitters.
3. **Embedding Generation:** Convert text chunks into numerical vector representations using Sentence Transformers.
4. **Vector Storage:** Store document embeddings in a FAISS vector database.
5. **Semantic Retrieval:** Retrieve relevant document chunks based on user queries.
6. **Response Generation:** Pass retrieved context and user queries to Google Gemini through LangChain.
7. **User Interaction:** Display context-aware responses through the Streamlit chatbot interface.

## 🔄 RAG Workflow

```text
PDF Documents
      |
      v
Document Loading (PyPDF)
      |
      v
Text Extraction
      |
      v
Text Chunking
      |
      v
Embedding Generation
      |
      v
FAISS Vector Database
      |
      v
User Query
      |
      v
Semantic Similarity Search
      |
      v
Relevant Context Retrieval
      |
      v
Google Gemini LLM
      |
      v
Context-Aware Response
      |
      v
Streamlit Chat Interface
```

## ✨ Key Features

- PDF-based knowledge retrieval.
- Semantic search using vector embeddings.
- Context-aware answer generation.
- Integration with Google Gemini.
- Interactive conversational interface.
- Retrieval-Augmented Generation architecture.

## 📂 Project Structure

```text
RAG_CHATBOT/
│
├── chatbot/
│   ├── Main application and supporting modules
│   └── Document processing and RAG components
│
├── requirements.txt
├── .gitignore
├── README.md
└── r.txt
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/LIKITHKOLLURU/RAG_CHATBOT.git
```

### 2. Navigate to the Project Directory

```bash
cd RAG_CHATBOT
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Environment Variables

Create a `.env` file and add your Google Gemini API key:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Never upload your actual API key to GitHub.

### 7. Run the Application

```bash
streamlit run chatbot/app.py
```

*Note: Adjust the application entry-point path if your main Python file has a different name.*

## 🔮 Future Enhancements

- Support for multiple document formats such as DOCX and TXT.
- Improved conversational memory for multi-turn interactions.
- Document source citations and reference highlighting.
- Advanced retrieval techniques such as hybrid search and reranking.
- Improved response accuracy through optimized chunking and retrieval.
- Deployment as a scalable cloud-based application.

## 👨‍💻 Project Information

**Project Name:** RAG-Based Intelligent Chatbot

**Domain:** Artificial Intelligence | Generative AI | Natural Language Processing

**Core Concepts:** Retrieval-Augmented Generation, Large Language Models, Semantic Search, Vector Databases, and Embeddings.

**GitHub Repository:** https://github.com/LIKITHKOLLURU/RAG_CHATBOT

---

*Developed as an AI-powered document question-answering application using Retrieval-Augmented Generation and Large Language Models.*
