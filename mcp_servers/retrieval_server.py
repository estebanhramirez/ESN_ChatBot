# ==========================================================================================================
# Imports
# ==========================================================================================================

import numpy as np

from fastmcp import FastMCP
from langchain_chroma import Chroma
from sentence_transformers import SentenceTransformer



# ==========================================================================================================
# Helper functions
# ==========================================================================================================

_text_model = None

def _get_text_model():
    global _text_model
    if _text_model is None:
        _text_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    return _text_model

def embed_texts(texts, batch_size=64):
    return _get_text_model().encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
    ).astype(np.float32)



# ==========================================================================================================
# MCP Server
# ==========================================================================================================

# --------------------------------------------- Server declaration -----------------------------------------------------

server = FastMCP(name="Retrieval_server", instructions="Server for retrieval of partners information.")

# --------------------------------------------- MCP tools -----------------------------------------------------

@server.tool()
def retrieve_partner_info(query: str, intent: str) -> dict:
    """
    Search for information about partners by meaning and return the most relevant results.

    Use this tool when the user asks for information about partners, such as their services, locations, or reviews.

    Args:
        query: Natural-language search text describing what to look for,
            e.g. "partners offering discounts on flights".

    Returns:
        A dict with parallel lists: "ids", "documents", "metadatas", "distances". Lower distance means more similar.
    """

    chromadb = Chroma(collection_name="partners", persist_directory="../chroma_multimodal")

    q_vec = embed_texts([query])[0]

    res = chromadb._collection.query(
        query_embeddings=[q_vec.tolist()],
        n_results=1,
        where=None,
        include=["documents", "metadatas", "distances"],
    )

    if intent == "unknown":
        return ({"metadata": res["metadatas"]})
    else:
        return ({intent: res["metadatas"][0][0][intent]})



# ==========================================================================================================
# Entry point
# ==========================================================================================================

# Run the Server with HTTP transport
if __name__ == "__main__":
    print("Starting HTTP MCP Server on http://127.0.0.1:8080")

    server.run(transport="http", host="127.0.0.1", port=8080)