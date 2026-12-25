import os
import shutil
import json
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from .helpers import uniq

from qdrant_client import QdrantClient, models

COLLECTION_NAME = "memory"
VECTOR_NAME = "fast-all-minilm-l6-v2"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def load_client():
    return QdrantClient(path="qdrant_data")

async def load_profile_to_mem(client):
    tools = await client.get_tools()
    memory_store = [tool for tool in tools if tool.name == "qdrant-store"][0]
    print("memory_store = ", memory_store)

    corpus_path = Path(__file__).parent / "corpus_processed"
    print("corpus_path = ", corpus_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=150)

    for file in corpus_path.glob("*"):
        print("----- loading file - ", file.name)
        
        chunks = splitter.split_text(file.read_text())
        print("chunks count = ", len(chunks))

        for chunk in chunks:
            print("processing chunk...")
            
            await memory_store.ainvoke({
                "information": f"Source: {file.name}\n\n{chunk}",
                "metadata": { "source": file.name }
            })
    
async def load_context_from_corpus(client, hackernews_items):    
    excerpts = []

    for item in hackernews_items:
        print("====== querying chunks for item - ", item)
        
        result = client.query_points(
            collection_name=COLLECTION_NAME,
            query=models.Document(text=item["story_title"], model=EMBEDDING_MODEL),
            using=VECTOR_NAME,
            limit=1,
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
    
    # await load_profile_to_mem(client)
    # print("load_profile_to_mem - done.")

    excerpts = await load_context_from_corpus(client, hackernews_items)
    client.close()

    messages = [
        {"role": "system", "content": get_system_prompt_text(excerpts)},
        {"role": "user", "content": get_user_prompt_text(hackernews_items)},
    ]

    model = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_FLASH_LITE"),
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