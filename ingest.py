import os
# PyMuPDFLoader - Best for large PDFs (500+ pages). Much more reliable than default PyPDF.
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


#setting up path

DATA_PATH = "data"                    # pdf to work on
CHROMA_PATH = "chroma_db"             # vector database folder
# EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Embedding model: converts text to vectors (384 dimensions)
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"  # 768 dimensions instead of MiniLM’s 384 more dimensions = better understands


def load_and_split_documents():    
    # Purpose: Load PDFs from data folder and split them into smaller chunks.
    print("Starting document loading process...")

    # Safety check: Does the data folder exist?
    if not os.path.exists(DATA_PATH):
        print(f"Error: Folder '{DATA_PATH}' does not exist.")
        print("Create the folder and put your PDF files inside it.")
        return []

    documents = []   # This will store all successfully loaded pages

    # Process each PDF file one by one (better error handling for large files)
    for filename in os.listdir(DATA_PATH):
        if filename.lower().endswith('.pdf'):
            filepath = os.path.join(DATA_PATH, filename)
            file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
            
            print(f"Processing: {filename} ({file_size_mb:.1f} MB)")

            try:
                # PyMuPDFLoader is powerful and handles large/complex PDFs better
                loader = PyMuPDFLoader(filepath)
                docs = loader.load()                    # Load all pages of this PDF
                documents.extend(docs)
                print(f"Successfully loaded {len(docs)} pages from {filename}")
                
            except Exception as e:
                print(f"Failed with PyMuPDF: {e}")
                print("This PDF might be protected or have complex structure.")

    print(f"\n Total pages loaded successfully: {len(documents)}")

    if len(documents) == 0:
        print("No PDFs could be loaded. Try with one smaller PDF first (under 100 pages).")
        return []


    # CHUNKING 
    # Why chunking is important:
    # 1. LLMs have limited context size (can't process 1200 pages at once)
    # 2. Smaller chunks = more precise retrieval
    # 3. Overlap prevents losing context between chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,           # Max characters per chunk
        chunk_overlap=250,        # Overlapping text between chunks for better context
        length_function=len,
        separators=["\n\n", "\n", ".", " ", ""]   # Smart splitting at natural boundaries
    )

    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks from your documents")
    
    return chunks


def create_vector_store(chunks):
    # Purpose: Convert text chunks into vectors and save them in Chroma vector database.
    # This is the core of RAG - making your documents searchable semantically.
    
    if not chunks:
        print("No chunks available to create vector store.")
        return None

    print("Converting chunks to embeddings and creating vector database...")

    # Load embedding model (downloads automatically first time)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # Create and save the vector database
    vectorstore = Chroma.from_documents(
        documents=chunks,              # Text chunks
        embedding=embeddings,          # Model to convert text → vectors
        persist_directory=CHROMA_PATH  # Save to disk so we don't lose it
    )

    print(f"Vector database created successfully at ./{CHROMA_PATH}")
    print(f"Total vectors stored: {len(chunks)}")
    return vectorstore


# Main execution block
if __name__ == "__main__":
    print("=" * 70)
    print("PERSONAL AI KNOWLEDGE ASSISTANT - INGESTION PROCESS")
    print("=" * 70)
    
    chunks = load_and_split_documents()
    
    if chunks:
        create_vector_store(chunks)
        print("\n INGESTION COMPLETED SUCCESSFULLY!")
        print("Personal knowledge base is now ready.")
        print("Next: We will create the query/chat interface.")
    else:
        print("\n Ingestion failed. Check errors above.")