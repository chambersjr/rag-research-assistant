import os
import time
import re
from pathlib import Path
import html

from dotenv import load_dotenv
from bs4 import BeautifulSoup
from markdownify import markdownify as md
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector


# Load environment variable from .env file
load_dotenv()

# Set directory
WATCH_DIR = r"./library_documents"

# Set up connection
CONNECTION_STRING = os.getenv("POSTGRES_CONNECTION_STRING")
COLLECTION_NAME = os.getenv("POSTGRES_COLLECTION_NAME")

# Set API key
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("CRITICAL: OPENAI_API_KEY is missing from your environment or .env file.")

# Initialize Embeddings and PGVector store
'''
LangChain supports many embeddings providers like OpenAI, Hugging Face, Cohere and Google.
LangChain can connect to different vector stores like Chroma, FAISS, Pinecone, Weaviate, Qdrant and Milvus.
'''

'''
OpenAIEmbeddings() looks in os.environ under the hood, finds OPENAI_API_KEY 
right where it expects it, and authenticates automatically.
'''
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vector_store = PGVector(
    embeddings=embeddings,
    collection_name=COLLECTION_NAME,
    connection=CONNECTION_STRING,
    use_jsonb=True,
)

# HTML Text Cleanup Function

def html_cleanup(html_soup):
    """
    Cleans up the HTML soup by removing unwanted elements, attributes, classes/ids, and phrases globally.
    """
    for tag in html_soup.find_all(["script", "noscript", "iframe", "style", "embed", "object", "nav", "footer"]):
        tag.decompose()

    noise = re.compile(
        r"cookie|banner|sidebar|footer|nav|related|social|share|ads|popup|modal|comment|newsletter|bread(?:crumb)?|teaser|recommended|login|subscribe|metadata|contact|next-steps|did-you-find|feedback",
        re.IGNORECASE
    )
    for element in html_soup.find_all(class_=noise):
        element.decompose()
    for element in html_soup.find_all(id=noise):
        element.decompose()

    # Pure regex search pattern for return/back navigation phrases
    return_link_pattern = re.compile(
        r"(?:return\s+to|back\s+to|top\s+of\s+page|previous\s+page)",
        re.IGNORECASE
    )

    # Check traditional structural tags (p, div) for standard static footers
    for el in html_soup.find_all(["p", "div"])[::-1]:
        text = re.sub(r'\s+', ' ', el.get_text()).strip()
        if return_link_pattern.search(text) and len(text) < 100:
            el.decompose()
    # Check raw text nodes / escaped strings for serialized JSON / experience fragments
    for text_node in html_soup.find_all(string=return_link_pattern):
        parent = text_node.parent
        if parent and len(text_node.strip()) < 200:
            parent.decompose()

    # Remove Featured content/article/sources
    featured_content_pattern = re.compile(r"^(?:featured\s+content|related\s+(?:content|articles|stories)|you\s+might\s+also\s+like|explore\s+more)", re.IGNORECASE)

    for el in html_soup.find_all(["h2", "h3", "h4", "h5", "h6", "div"]):
        text = re.sub(r'\s+', ' ', el.get_text()).strip()
        if featured_content_pattern.search(text) and len(text) < 100:
            el.decompose()

    # Remove Create Account links
    create_account_pattern = re.compile(
    r"create\s+(?:an?\s+|your\s+)?(?:aws\s+)?account|"
    r"sign\s+up|register\s+now|join\s+today",
    re.IGNORECASE,
    )
    for el in html_soup.find_all(True):
        text_content = el.get_text()
        if any(term in text_content for term in ["apiUrl", "errorMsg", "noResultMsg"]) or create_account_pattern.search(text_content):
            if len(text_content.strip()) < 400:
                el.decompose()

    replacements = []
    for text_node in html_soup.find_all(string=True):
        if "<h" in text_node or "<p" in text_node or "&lt;h" in text_node or "&lt;p" in text_node:
            unescaped_text = html.unescape(text_node)
            # If unescaping exposes actual HTML tags, parse and replace the text node
            if "<h" in unescaped_text or "<p" in unescaped_text:
                new_soup = BeautifulSoup(unescaped_text, "html.parser")
                replacements.append((text_node, new_soup))
    for text_node, new_soup in replacements:
        text_node.replace_with(new_soup)

    for span in html_soup.find_all("span"):
        span.unwrap()

    return html_soup

# Process new html
def new_html(file_path: str, file_name: str) -> Document:
    print("[+] New file is a html. Beginning text extraction...")

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        html_content = f.read()

    soup = BeautifulSoup(html_content, features="html.parser")

    main_content = (
        soup.find("main")
        or soup.find("article")
        or soup.find("div", class_=re.compile(r"cmp-text|experiencefragment|parsys|content|article|body", re.IGNORECASE))
        or soup.find("body")
    )
    target = main_content if main_content else soup

    # Clean the soup globally (now spans and headers will be correctly targeted)
    target = html_cleanup(target)

    # Convert the cleaned HTML to Markdown
    markdown_text = md(str(target), heading_style="ATX")

    # Clean Markdown formatting
    markdown_text = re.sub(r'^(#+)\s+\*\*(.*?)\*\*', r'\1 \2', markdown_text, flags=re.MULTILINE)
    markdown_text = re.sub(r'\[(#{1,6}\s+[^\]]+)\]\([^)]+\)', r'\1', markdown_text)
    markdown_text = re.sub(r'(?<!\!)\[(.*?)\]\((.*?)\)', r'\1', markdown_text)
    markdown_text = re.sub(r'!\[.*?\]\(.*?\)', '', markdown_text)
    markdown_text = re.sub(r'^(Loading\s*){2,}', '', markdown_text, flags=re.MULTILINE)
    markdown_text = re.sub(r' +$', '', markdown_text, flags=re.MULTILINE)
    markdown_text = re.sub(r'\n\s*\n', '\n\n', markdown_text).strip()

    metadata = {"source": file_name, "title": Path(file_path).stem}

    print("[+] Text extraction complete.")
    return Document(page_content=markdown_text, metadata=metadata)


# Process new pdf
def new_pdf(file_path: str, file_name: str) -> Document:
    print("[+] New file is a pdf. Beginning text extraction...")
    # Load the document using loader
    loader = PyMuPDF4LLMLoader(
        file_path=file_path,
        mode="single",
    )
    document = loader.load()
    assert len(document) == 1

    # Set the source metadata
    document[0].metadata["source"] = file_name
    document[0].metadata["title"] = Path(file_name).stem

    key_rmv = {'author', 'subject', 'keywords'}
    document[0].metadata = {k: v for k, v in document[0].metadata.items() if k not in key_rmv}

    print("[+] Text extraction complete.")

    return document[0]

# Split and Chunk Document Text
def get_chunks(document: Document, split_headers: list , chunk_size: int, chunk_overlap: int) -> list:
    """
    First, split the document into sections based on headers (MarkdownHeaderTextSplitter).
    Then, further split each section into chunks of text (RecursiveCharacterTextSplitter).
    This creates smaller chunks, allowing further control of the chunk size.

    :param document: Langchain document from extracted text in Markdown format (pdf or html)
    :param split_headers: List of headers to split chunks by
    :param chunk_size: The maximum length (measured in characters or tokens) allowed for each individual text chunk.
    :param chunk_overlap:  The number of characters or tokens shared between the end of one chunk and the beginning of the next chunk.
    :return: List of Langchain documents, each containing a chunk of text and metadata.
    """

    # Instantiate Splitter Objects (Markdown Headers & Recursive Character)
    markdown_splitter = MarkdownHeaderTextSplitter(split_headers)
    rec_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    # Split Text using Markdown Headers
    md_header_splits = markdown_splitter.split_text(document.page_content)

    # Split Text using Recursive Character Splitter
    chunks = rec_splitter.split_documents(md_header_splits)

    # Combine metadata from original document with chunk metadata
    for chunk in chunks:
        chunk.metadata = {**document.metadata, **chunk.metadata}

    return chunks

# Process new files
def process_file(file_path: str):
    """
    1. Parses a file dynamically based on extension (html vs pdf)
    2. Creates list of Langchain documents containing chunks of text and metadata.
    3. Adds it to the vector store.

    Input: The html or pdf file path as a string
    Output: None
    """

    # Get file name
    file_name = os.path.basename(file_path)
    print(f"\n[+] Processing {file_name}")

    time.sleep(1)

    try:
        # Condition: if web export/html document use:
        if "web-export" in file_name.lower() or file_path.endswith(".html") or file_path.endswith(".htm"):
            doc = new_html(file_path, file_name)
        # pdf use PyMuPDF4LLMLoader
        elif file_path.lower().endswith(".pdf"):
            doc = new_pdf(file_path, file_name)

        else:
            print("[!] Unsupported file type. Only .pdf and .html files are supported.")
            print(f"[!]Skipping {file_name}")

        if not doc:
            print(f"[!] No content extracted from {file_name}")
            return

        # Split into chunks
        # Specify header groups: split a markdown file by a specified set of headers
        headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
            ("####", "Header 4"),
            ("#####", "Header 5"),
            ("######", "Header 6")
    ]
        chunk_size, chunk_overlap = 1000, 150

        # Run splitters to get list of documents
        chunks = get_chunks(doc, headers_to_split_on, chunk_size, chunk_overlap)

        # add chunks to postgresql
        vector_store.add_documents(documents=chunks)
        print(f"[✔] Successfully indexed {len(chunks)} chunks from {file_name}")

    except Exception as e:
        print(f"[!] Error processing {file_name}: {e}")

class ResearchLibraryHandler(FileSystemEventHandler):
    """
    Handles file system events for the research library directory.
    Watchdog library provides a dedicated FileSystemEventHandler class designed
    to react whenever a file changes (created, modified, or deleted) in a folder.
    """
    def __init__(self, on_complete_callback=None):
        super().__init__()
        self.on_complete_callback = on_complete_callback

    def on_created(self, event):
        if not event.is_directory:
            print(f"\n[+] File added to {WATCH_DIR}: {event.src_path}")
            print()
            process_file(event.src_path)

            # Trigger callback once file processing and vector indexing complete
            # If the callback exists, call it.
            if self.on_complete_callback:
                self.on_complete_callback()
        else:
            print(f"\n[+] New directory added to {WATCH_DIR}: {event.src_path}")

def start_file_watcher(on_complete_callback=None):
    os.makedirs(WATCH_DIR, exist_ok=True)
    event_handler = ResearchLibraryHandler(on_complete_callback=on_complete_callback)
    observer = Observer()
    observer.schedule(event_handler, path=WATCH_DIR, recursive=False)
    observer.start()

    try:
        while True:
            time.sleep(2)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()

if __name__ == "__main__":
    print(f"\n[⏻] Monitoring folder {WATCH_DIR}")
    start_file_watcher()

