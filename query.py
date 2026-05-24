import os
# Chroma: vector database where all document chunks are stored
from langchain_chroma import Chroma

# HuggingFaceEmbeddings: Converts questions into vectors for semantic search
from langchain_huggingface import HuggingFaceEmbeddings

# Ollama: Allows us to use local LLMs like llama3.2, phi4-mini, etc.
from langchain_community.llms import Ollama

# ChatPromptTemplate: Helps create well-structured prompts for the LLM
from langchain_core.prompts import ChatPromptTemplate


# CONFIGURATION

CHROMA_PATH = "chroma_db"              # Path to our saved vector database
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"   # Same embedding model used during ingestion
LLM_MODEL = "phi4-mini"                 # Local LLM we downloaded via Ollama



def get_vectorstore():
    
    # Purpose: Load the existing Chroma vector database from disk.
    # Why: So we can search through all the document chunks we created earlier.
    print("Loading vector database...")
    
    # Use the same embedding model that was used during ingestion
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    
    # Load the persisted Chroma database
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )
    
    print(f"Vector database loaded successfully! ({CHROMA_PATH})")
    return vectorstore


def create_rag_chain():
    # Purpose: Build the complete RAG (Retrieval + Generation) pipeline.
    # This is the heart of the system.
    # Step 1: Load vector database
    vectorstore = get_vectorstore()
    
    # Step 2: Create Retriever
    # Retriever finds the most relevant chunks for a given question
    retriever = vectorstore.as_retriever(
        search_type="similarity",      # Use cosine similarity for semantic search
        search_kwargs={"k": 5}         # Retrieve top 5 most relevant chunks
    )
    print("Retriever created (will fetch top 5 relevant chunks)")

    # Step 3: Load Local LLM
    # Ollama runs the model locally on your computer
    llm = Ollama(
        model=LLM_MODEL,
        temperature=0.4,          # Controls creativity (0.0 = focused, 1.0 = creative)
        num_ctx=4096,              # Context window size
        num_predict=4096             # Number of tokens to generate in the answer (adjust as needed) or size of the context window
    )
    print(f"LLM loaded: {LLM_MODEL}")

    # Step 4: Create a high-quality prompt template
    prompt_template = ChatPromptTemplate.from_template("""
You are an intelligent, honest, and accurate AI assistant.
Your job is to answer questions based **only** on the user's personal documents.

Context from user's documents:
{context}

Question: {question}

Rules you must follow:
- Answer ONLY using the information provided in the context above.
- If the context doesn't contain enough information, say: "I don't have sufficient information in my knowledge base to answer this question."
- Do not hallucinate or make up information.
- Be clear, concise, and well-structured.
- Use bullet points or numbered lists when helpful.

Answer:
""")

    # Step 5: Define the RAG function that combines everything
    def answer_question(question: str):
        print(f"\n Question: {question}")
        
        # Retrieval Step
        retrieved_docs = retriever.invoke(question)
        context = "\n\n".join([doc.page_content for doc in retrieved_docs])
        
        print(f"Retrieved {len(retrieved_docs)} relevant document chunks")

        # Generate Answer
        chain = prompt_template | llm
        response = chain.invoke({"context": context, "question": question})
        
        print(f"Answer generated\n")
        return response.strip()

    return answer_question


#EXECUTION
if __name__ == "__main__":
    print("=" * 70)
    print("PERSONAL AI KNOWLEDGE ASSISTANT - QUERY MODE")
    print("=" * 70)
    
    # Build the RAG pipeline
    qa_chain = create_rag_chain()
    
    print("\nSystem is ready! You can now ask questions about your documents.")
    print("   Type 'exit' or 'quit' to stop.\n")
    
    # Interactive loop
    while True:
        try:
            question = input("You: ").strip()
            
            if question.lower() in ['exit', 'quit', 'q']:
                print("Goodbye!")
                break
                
            if question:
                answer = qa_chain(question)
                print(f"Assistant: {answer}\n")
                
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")