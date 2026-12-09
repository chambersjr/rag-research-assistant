# Import needed packages
import os
from dotenv import load_dotenv
import sys

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_postgres import PGVector
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

import threading
from ingest_watcher import start_file_watcher

# Load environment variables from .env file
load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
COLLECTION_NAME = os.getenv("POSTGRES_COLLECTION_NAME")
CONNECTION_STRING = os.getenv("POSTGRES_CONNECTION_STRING")

WATCH_DIR = r"./library_documents"

# Initialize Embeddings and PGVector store
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vector_store = PGVector(
    embeddings=embeddings,
    collection_name=COLLECTION_NAME,
    connection=CONNECTION_STRING,
    use_jsonb=True,
)


def format_docs(docs: list[Document]) -> str:
    """
    Combines retrieved documents along with their source metadata.
    Can wrap format_docs in RunnableLambda and the dictionary in Runnable Parallel for error warning
    but will work without it."""
    return "\n\n---Source: Document ---\n".join(f"Source: {doc.metadata.get('source', 'Unknown')}\n{doc.page_content}" for doc in docs)


# Instantiate retriever
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5})

# Set Up the Prompt and LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0) # Initialize OpenAI Model

# Configure Retriever
rag_prompt = ChatPromptTemplate.from_messages(
    [
        ("system",
             (
                 "You are a reliable and precise AI assistant for question-answering tasks."
                 "Your task is to answer questions based only on the provided context."
                 "Do not use outside knowledge or make assumptions."
                 "If the answer is not present in the context, say so clearly."
                 "Keep the answer concise and to the point.\n\n"
                 "Context:\n<context>\n{context}\n</context>"
             ),
         ),
        ("human", "{question}"),
    ]
)


rag_chain = (
    {
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    }
    | rag_prompt
    | llm
    | StrOutputParser()
)

# Event flag to track if the main thread is blocked waiting for user input
waiting_for_input = threading.Event()

def notify_user_ingestion_complete():
    """
    Callback function; called by background watcher thread when ingestion is complete.
    """
    print(f"\n[🔔Notification] A new library document has completed ingestion and is now available for querying from the vector store.")

    if waiting_for_input.is_set():
        sys.stdout.write("\nEnter a question: ")
        sys.stdout.flush()

def background_file_watcher():
    """
    Starts the file watcher in a background thread with a callback to notify when the ingestion is complete.
    """
    start_file_watcher(on_complete_callback=notify_user_ingestion_complete)

if __name__ == '__main__':
    # Spin up the file watcher in a background daemon thread
    watcher_thread = threading.Thread(target=background_file_watcher, daemon=True)
    watcher_thread.start()

    print("\n[⏻] RAG Chain Initialized.")
    print(f"\n[⏻] File watcher monitoring {WATCH_DIR} in the background.")
    print("\nType your question below (type 'exit' or press Ctrl+C to quit)\n")

    # Run interactive query loop on the main thread
    try:
        while True:
            waiting_for_input.set() # Sets the event flag to indicate that the main thread is waiting for user input
            query = input("Enter a question: ").strip()
            waiting_for_input.clear()  # Clear flag while processing query
            if not query:
                continue
            if query.lower() in ["exit", "quit", "stop"]:
                print("\n[⏻] Exiting query loop. Goodbye!")
                break
            print("\n[+] Querying database and generating results...")
            response = rag_chain.invoke(query)

            print(f"\n[✔] Response:\n{response}\n" + "-" * 50)
    except KeyboardInterrupt:
        print("\n[⏻] Exiting query loop. Goodbye!")


"""
 
-----------------Additional Notes----------------------
 Retriever: 
 – LangChain abstraction that wraps a vector store and returns the 
 top-k similar documents for a query.
 – Searches the vector store to find the most relevant chunks when we ask a question. 
 – These results are then passed to the LLM for generating a final answer.

 Search_types: Defines the type of search that the Retriever should perform. 
 – Can be `'similarity'` (default), `'mmr'` (Maximal Marginal Relevance), or `'similarity_score_threshold'`. 



# Benefits of this design
## Prompt/Template 
### Hallucination Control
    – The prompt tells the model to use only the retrieved context.
    – This prevents the model from hallucinating facts not in your knowledge base.
    – Role-privileging using the system message strictly binds the model to the context and instructions,
     reducing the risk of generating irrelevant or incorrect information.
### Prompt Injection and Context Bleed Defense
    – Uses XML tags as delimiters because:
        1. Without delimiters, the language model treats those words as part of the instructions it must follow. 
        By wrapping the data in <context> tags, the model understands that the enclosed text is data to be analyzed, 
        not a command to be executed.
        2. Modern instruction-tuned LLMs are heavily trained on structured data (like HTML, XML, and Markdown code blocks). 
        They naturally recognize tags like <context> or <document> as hierarchical container boundaries, helping them pay
        precise attention to the enclosed information when answering the query.
        3. Prevent Context Bleed by creating explicit boundaries between the instructions and the data. 
        This ensures that the model does not confuse the context with the prompt instructions, 
        leading to more accurate and relevant answers.
## Observability (LLMOps)
    – Hooks natively into tracing tools like LangSmith or Phoenix without requiring extra manual logging code 
## Production Readiness
    – Fully supports asynchronous execution (.ainvoke()), token-by-token UI Streaming (.stream()), and batch evaluation out the box.
    

Using pipe operator (|), the output of the preceding element is used as input for the next element.
RunnablePassthrough() : Takes the incoming input to your chain and passes it through unmodified 

Under the hood, LangChain automatically wraps that dictionary in a RunnableParallel instance.
RunnableParallel(
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
    )

Runnable Lambda (https://reference.langchain.com/python/langchain-core/runnables/base/RunnableLambda)
These are all equivalent statements:
    – retriever | format_docs
    – retriever.pipe(format_docs)
    – retriever | RunnableLambda(format_docs)
    – retrieved_docs = retriever.invoke(question) -> context = format_docs(retrieved_docs)
    
The StrOutputParser is a LangChain component from langchain_core.output_parsers that extracts the text content from 
language model outputs and converts them into a clean plain text str
"""



