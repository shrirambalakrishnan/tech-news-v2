import os
from qdrant_client import models
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from qdrant_client import QdrantClient

COLLECTION_NAME = "memory_v2" # embeddings based on Gemini model
EMBEDDING_MODEL = "gemini-embedding-001"
VECTOR_SIZE = 3072
CHUNK_SIZE=500
CHUNK_OVERLAP=100

def load_client():
    return QdrantClient(path="qdrant_data")

def load_embedder():
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        project=os.getenv("GCP_PROJECT_ID"),
        location="us-central1",
    )

def load_profile_to_mem(client):
    print("===== loading profile info to memory...")

    if client.collection_exists(COLLECTION_NAME):
        print("collection already exists. Skipping reload to memory!!!")
        return

    corpus_path = Path(__file__).parent / "corpus_processed"
    print("corpus_path = ", corpus_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE,chunk_overlap=CHUNK_OVERLAP)

    all_chunks = []
    for file in sorted(corpus_path.glob("*")):
        print("----- loading file - ", file.name)
        
        file_chunks = splitter.split_text(file.read_text())
        print("file_chunks count = ", len(file_chunks))

        for chunk in file_chunks:
            all_chunks.append({
                "document": f"Source: {file.name}\n\n{chunk}",
                "metadata": { "source": file.name }
            })

    print("all_chunks count = ", len(all_chunks))

    texts = []
    for chunk in all_chunks:
        texts.append(chunk["document"])
    embedder = load_embedder()

    print("~~~~~~~~ embedding chunks....")
    vectors = embedder.embed_documents(texts)
    print("~~~~~~~~ embedding complete!")
    
    print("vectors count = ", len(vectors))

    if client.collection_exists(COLLECTION_NAME):
        print("deleting collection - ", COLLECTION_NAME)
        client.delete_collection(COLLECTION_NAME)

    print("creating collection - ", COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE),
    )

    if len(all_chunks) != len(vectors):
        raise ValueError("chunks and vectors count do not match!!!")

    points = []
    for index in range(len(all_chunks)):
        chunk = all_chunks[index]
        vector = vectors[index]
        point = models.PointStruct(
            id=index,
            vector=vector,
            payload=chunk,
        )
        points.append(point)
    print("points count = ", len(points))

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
    )
    stored_client_count = client.count(COLLECTION_NAME)
    print("stored_client_count = ", stored_client_count)