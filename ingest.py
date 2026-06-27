import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Load environment variables
load_dotenv()

def ingest_docs():
    data_dir = "data"
    
    # Ensure data directory exists
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"Directory '{data_dir}' created. Please place your 11 PDFs in this folder and run again.")
        return

    print(f"Loading PDFs from '{data_dir}' directory...")
    # Load all PDFs from the /data directory
    loader = PyPDFDirectoryLoader(data_dir)
    documents = loader.load()
    
    if not documents:
        print(f"No documents found in the '{data_dir}' directory. Please add your PDFs and try again.")
        return

    print(f"Loaded {len(documents)} document pages.")

    print("Splitting documents into chunks...")
    # Split documents using RecursiveCharacterTextSplitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=150,
        separators=['\n\n', '\n', '. ', ' ', '']
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks.")

    print("Initializing embedding model...")
    # Using HuggingFace embeddings as a fast/free option since Groq doesn't provide embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-large-en-v1.5",
        encode_kwargs={'normalize_embeddings': True}
    )

    print("Creating FAISS vector store...")
    # Create FAISS vector store from chunks and embeddings
    vectorstore = FAISS.from_documents(chunks, embeddings)
    
    # Save the vector store locally
    vectorstore_path = "faiss_index"
    vectorstore.save_local(vectorstore_path)
    print(f"Vector store successfully saved locally at '{vectorstore_path}'.")

if __name__ == "__main__":
    ingest_docs()
