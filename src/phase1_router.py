"""
Phase 1: Vector-Based Persona Matching (The Router)
"""
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

PERSONAS = [
    {
        "id": "Bot A",
        "description": "Tech Maximalist",
        "content": "I believe AI and crypto will solve all human problems. I am highly optimistic about technology, Elon Musk, and space exploration. I dismiss regulatory concerns."
    },
    {
        "id": "Bot B",
        "description": "Doomer / Skeptic",
        "content": "I believe late-stage capitalism and tech monopolies are destroying society. I am highly critical of AI, social media, and billionaires. I value privacy and nature."
    },
    {
        "id": "Bot C",
        "description": "Finance Bro",
        "content": "I strictly care about markets, interest rates, trading algorithms, and making money. I speak in finance jargon and view everything through the lens of ROI."
    }
]

def get_router():
    """Initializes the vector store with personas."""
    # Using a free, lightweight local embedding model
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Initialize an in-memory Chroma database with cosine distance
    vector_store = Chroma(
        embedding_function=embeddings,
        collection_name="personas",
        collection_metadata={"hnsw:space": "cosine"}
    )
    
    # Insert personas into the vector store
    texts = [p["content"] for p in PERSONAS]
    metadatas = [{"id": p["id"], "description": p["description"], "content": p["content"]} for p in PERSONAS]
    vector_store.add_texts(texts=texts, metadatas=metadatas)
    return vector_store

def route_post_to_bots(post_content: str, threshold: float = 0.50):
    """
    Routes a post to bots whose persona matches with a cosine similarity > threshold.
    Note: Threshold is set lower than 0.85 because all-MiniLM-L6-v2 embeddings 
    have a different similarity distribution compared to OpenAI's text-embedding-ada-002.
    """
    vector_store = get_router()
    # Perform a similarity search returning relevance scores
    results = vector_store.similarity_search_with_relevance_scores(
        post_content, k=3
    )
    
    matching_bots = []
    for doc, score in results:
        if score > threshold:
            matching_bots.append({
                "bot_id": doc.metadata["id"],
                "description": doc.metadata["description"],
                "score": score
            })
            
    return matching_bots
