from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import chromadb
import os

# Initialize embedding model
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def process_document(file_path):
    """Loads a PDF and splits it into chunks."""
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    splits = text_splitter.split_documents(docs)
    return splits

def create_vector_store(splits, collection_name="dialectic_docs"):
    """Creates an in-memory Chroma vector store."""
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        collection_name=collection_name
    )
    return vectorstore

def get_retriever(vectorstore):
    """Returns a retriever interface from the vector store."""
    return vectorstore.as_retriever(search_kwargs={"k": 5})
