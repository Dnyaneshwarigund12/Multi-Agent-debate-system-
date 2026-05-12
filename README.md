# Dialectic-RAG

Dialectic-RAG is a Streamlit application that answers questions about a PDF using a retrieval-augmented generation (RAG) pipeline and a small multi-agent debate system.

Instead of returning a single direct answer, the app runs three roles:

- `Synthesizer` drafts an answer from retrieved document chunks.
- `Skeptic` critiques the draft for unsupported or weak claims.
- `Judge` produces the final structured conclusion after the debate loop finishes.

## Features

- Upload a PDF and ask natural-language questions about its contents
- Split and embed document text for semantic retrieval
- Retrieve relevant context with Chroma
- Run a LangGraph debate loop between specialized agents
- Display the debate log and final judgment in a Streamlit UI
- Use Groq-hosted LLMs for fast response generation

## How It Works

1. A PDF is uploaded in the Streamlit interface.
2. The document is loaded with `PyPDFLoader`.
3. The text is chunked with `RecursiveCharacterTextSplitter`.
4. Chunks are embedded with the Hugging Face model `all-MiniLM-L6-v2`.
5. The embeddings are stored in an in-memory Chroma vector store.
6. The app retrieves the most relevant chunks for the user query.
7. A LangGraph workflow runs:
   - `Synthesizer` proposes an answer
   - `Skeptic` reviews the answer against the retrieved context
   - the loop repeats until the answer is accepted or the revision limit is reached
   - `Judge` writes the final report

## Tech Stack

- `Streamlit` for the web UI
- `LangChain` for prompts, loaders, and model integration
- `LangGraph` for the multi-agent workflow
- `Chroma` for vector storage
- `sentence-transformers` / Hugging Face embeddings for document indexing
- `Groq` for LLM inference

## Project Structure

```text
.
|-- app.py
|-- requirements.txt
|-- sample_research.pdf
`-- src/
    |-- agents.py
    |-- graph.py
    |-- rag_pipeline.py
    `-- __init__.py
```

### Key Files

- `app.py`  
  Streamlit interface for uploading PDFs, entering questions, and showing the debate output.

- `src/rag_pipeline.py`  
  Handles PDF loading, chunking, embeddings, and vector-store creation.

- `src/agents.py`  
  Defines the Synthesizer, Skeptic, and Judge LLM behaviors.

- `src/graph.py`  
  Builds the LangGraph workflow and controls the debate loop.

- `sample_research.pdf`  
  Sample document you can use for a quick test.

## Requirements

- Python 3.10+ recommended
- A valid Groq API key

## Installation

1. Create and activate a virtual environment.

```powershell
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies.

```powershell
pip install -r requirements.txt
```

3. Create a `.env` file in the project root and add your Groq key.

```env
GROQ_API_KEY=your_groq_api_key_here
```

## Running the App

Start the Streamlit app with:

```powershell
streamlit run app.py
```

Then open the local URL shown in the terminal.

## Usage

1. Launch the app.
2. Enter your Groq API key in the sidebar, or provide it through `.env`.
3. Upload a PDF document.
4. Wait for the vector database to be created.
5. Ask a question about the uploaded document.
6. Review the debate log and final judgment.

## Debate Flow

The application uses a revision loop controlled by LangGraph:

- The `Synthesizer` answers using only retrieved context.
- The `Skeptic` checks whether the answer is supported and properly quoted.
- If the answer is not strong enough, the `Synthesizer` revises it.
- After the retry limit is reached, or the answer is judged perfect, the `Judge` returns the final result.

## Notes

- The current vector store is created in memory for the active session.
- The default retriever returns the top 5 matching chunks.
- The app currently accepts PDF files only.
- The maximum number of debate revisions is configured in `app.py`.

## Troubleshooting

### App stops before loading

Make sure `GROQ_API_KEY` is set correctly in the sidebar or `.env`.

### PDF processing fails

Check that the uploaded file is a readable PDF and that all dependencies installed successfully.

### Model or API errors

Verify your Groq API key, model availability, and network connectivity.

## Future Improvements

- Persist the vector store across sessions
- Support multiple document uploads
- Add source-citation rendering in the UI
- Expose model and retrieval settings in the sidebar
- Add automated tests for the workflow and UI behavior

## License

No license file is currently included in this repository.
