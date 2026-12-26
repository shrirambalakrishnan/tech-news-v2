from dotenv import load_dotenv
import os
import json
from langchain_google_genai import ChatGoogleGenerativeAI
from qdrant_client import QdrantClient

from .helpers import uniq
from .rag import load_profile_to_mem, load_embedder, CHUNK_SIZE, CHUNK_OVERLAP

load_dotenv()

COLLECTION_NAME = "memory_v2" # embeddings based on Gemini model
EMBEDDING_MODEL = "gemini-embedding-001"
VECTOR_SIZE = 3072
SEARCH_LIMIT=1
CLASSIFICATION_MODEL=os.getenv("GEMINI_FLASH_LITE")

def load_client():
    return QdrantClient(path="qdrant_data")

async def load_context_from_corpus(client, hackernews_items):    
    excerpts = []

    embedder = load_embedder()

    for item in hackernews_items:
        print("====== querying chunks for item - ", item)
        
        result = client.query_points(
            collection_name=COLLECTION_NAME,
            query=embedder.embed_query(text=item["story_title"]),
            limit=SEARCH_LIMIT,
        )

        for point in result.points:
            print(point.model_dump_json(indent=2))
            print(round(point.score, 3), item["story_title"], "->", point.payload["metadata"]["source"])
            excerpts.append(point.payload["document"])

    uniq_excerpt_text = uniq(excerpts)
    print("------ uniq_excerpt_text -----")

    return uniq_excerpt_text

def get_system_prompt_text(excerpts):
    rendered = ""
    for excerpt in excerpts:
        rendered += "----- Excerpt -----\n" + excerpt + "\n\n"
    
    return f"""You are a Hacker News story classifier that selects stories matching a specific reader's technical interests.

        The excerpts below are taken from documents the reader collected: repository READMEs, blog posts, and white papers they are interested in. Treat them as evidence of the reader's technical interests.

        {rendered}

        Classify a story as relevant if its title indicates it covers a topic these excerpts show the reader cares about, or a closely related technical topic. Generalize sensibly - an excerpt implies interest in adjacent subtopics within the same domain - but do NOT include stories that merely sit in the broad software industry without matching these interests.

        Do NOT classify as relevant:
        - Tech industry news, business, fundraising, or hiring
        - Tech policy, regulation, or privacy law
        - Science that is not computer science (physics, biology, space)
        - General-interest or cultural stories, even if tech-adjacent
        - Topics outside the interests evidenced above

        Return ONLY a JSON array of story IDs that are relevant.
        No explanation, no markdown fences, no wrapping.
        Example response: [123, 456, 789]
    """

def get_user_prompt_text(hackernews_items):
    user_prompt = ""
    for item in hackernews_items:
        user_prompt += "Story Id: " + item["story_id"] + ", Story Title: " + item["story_title"] + "\n"

    return user_prompt

async def classify_v2(hackernews_items):
    client = load_client()
    print("load client - done.")
    
    load_profile_to_mem(client)
    print("load_profile_to_mem - done.")

    excerpts = await load_context_from_corpus(client, hackernews_items)
    client.close()

    messages = [
        {"role": "system", "content": get_system_prompt_text(excerpts)},
        {"role": "user", "content": get_user_prompt_text(hackernews_items)},
    ]

    model = ChatGoogleGenerativeAI(
        model=CLASSIFICATION_MODEL,
        project=os.getenv("GCP_PROJECT_ID"),
    )

    res = model.invoke(messages)
    res_text_json = json.loads(res.text)
    print("res_text_json = ", res_text_json)

    print("~~~~~~~~~~~~~ res.usage_metadata ~~~~~~~~~~~~~")
    print(res.usage_metadata)

    print("~~~~~~~~~~~~~ res.response_metadata ~~~~~~~~~~~~~")
    print(res.response_metadata)
    
    story_ids_as_string = [str(i) for i in res_text_json]
    print("story_ids_as_string = ", story_ids_as_string)
    
    return story_ids_as_string

def run_config_v2():
    return {
        "classifier_version": "v2",
        "embedding_model": EMBEDDING_MODEL,
        "vector_size": VECTOR_SIZE,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "search_limit": SEARCH_LIMIT,
        "classification_model": CLASSIFICATION_MODEL,
    }