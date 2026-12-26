from dotenv import load_dotenv
import os
import shutil
import json
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain.tools import tool

from .rag import EMBEDDING_MODEL, VECTOR_SIZE, CHUNK_SIZE, CHUNK_OVERLAP, load_embedder, load_profile_to_mem, load_client

load_dotenv()
SEARCH_LIMIT=3
CLASSIFICATION_MODEL=os.getenv("GEMINI_FLASH_LITE")
COLLECTION_NAME="memory_v2" # embeddings based on Gemini model

def get_system_prompt_text():
    return """You are a Hacker News story classifier that selects stories matching a specific reader's technical interests.

        You are given a list of top Hacker News stories list.

        For the purpose of finding stories that will be relevant to the user, you have a tool - "qdrant-find". It 
        searches documents the reader read, written and collected: READMEs from their repos, their blog posts,
        research papers read and notes from blog posts read by the user. It matches by meaning. It can not list files
        or user profile.

        Follow these steps:
        1. Call qdrant-find exactly once for every story, using the story's title as the query. Never combine titles in one query, and do not skip any story.
        2. Make all of these calls together in a single turn.
        3. Do not make any other searches.
        4. For each story, read the chunks its search returned. The search always returns something, so many chunks will be unrelated. Ignore those.
        5. Judge every story using only its own chunks:
            - topic: what the story is about, from its title. If the title does not make this clear, write "unclear".
            - evidence: the source file and the subject it shares with the story, or "none".
            - relevant: true only if the topic is clear AND the evidence names the same specific subject. Otherwise false.
            Sounding technical is not enough. Sharing a broad area such as "software", "performance" or "systems" is not evidence. Reference lists, acknowledgements and licenses
            are never evidence.

        Do NOT classify as relevant:
        - Tech industry news, business, fundraising, or hiring
        - Tech policy, regulation, or privacy law
        - Science that is not computer science (physics, biology, space)
        - General-interest or cultural stories, even if tech-adjacent
        - Topics outside the interests evidenced above

        Return ONLY a JSON array with one object per story, in this key order. No markdown fences.
        Example response:
        [{"id": 123, "topic": "Raft library", "evidence": "raft.txt: consensus", "relevant": true},
        {"id": 456, "topic": "unclear", "evidence": "none", "relevant": false}]
    """

def get_user_prompt_text(hackernews_items):
    user_prompt = ""
    for item in hackernews_items:
        user_prompt += "Story Id: " + item["story_id"] + ", Story Title: " + item["story_title"] + "\n"

    return user_prompt

async def classify_v3(hackernews_items):
    client = load_client()
    print("load client - done.")

    try:
        load_profile_to_mem(client)
        print("load_profile_to_mem - done.")

        model = ChatGoogleGenerativeAI(
            model=CLASSIFICATION_MODEL,
            project=os.getenv("GCP_PROJECT_ID"),
        )

        find_tool = create_find_tool(client)
        agent = create_agent(
            model=model,
            tools=[find_tool],
            system_prompt=get_system_prompt_text()
        )

        result = await agent.ainvoke({
            "messages": [
                {
                    "role": "user", 
                    "content": get_user_prompt_text(hackernews_items)
                }
            ]
        })
    finally:
        client.close()

    print("~~~~~~~~~~~~~ agent execution tracking data ~~~~~~~~~~~~~")
    for message in result["messages"]:
        message.pretty_print()

    res = result["messages"][-1]

    print("~~~~~~~~~~~~~ verdicts ~~~~~~~~~~~~~")
    verdicts = json.loads(res.text)
    for verdict in verdicts:
        print(verdict)

    res_text_json = [v["id"] for v in verdicts if v["relevant"]]
    print("res_text_json = ", res_text_json)

    print("~~~~~~~~~~~~~ res.usage_metadata ~~~~~~~~~~~~~")
    print(res.usage_metadata)

    print("~~~~~~~~~~~~~ res.response_metadata ~~~~~~~~~~~~~")
    print(res.response_metadata)
    
    story_ids_as_string = [str(i) for i in res_text_json]
    print("story_ids_as_string = ", story_ids_as_string)
    
    return story_ids_as_string

def run_config_v3():
    return {
        "classifier_version": "v3",
        "embedding_model": EMBEDDING_MODEL,
        "vector_size": VECTOR_SIZE,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "search_limit": SEARCH_LIMIT,
        "classification_model": CLASSIFICATION_MODEL,
    }


def create_find_tool(client):
    embedder = load_embedder()

    @tool("qdrant-find")
    def find_in_memory(query):
        """Search the reader's documents by meaning. Returns the closest chunks."""
        query_vector = embedder.embed_query(text=query)

        result = client.query_points(
            query=query_vector,
            collection_name=COLLECTION_NAME,
            limit=SEARCH_LIMIT,
        )

        text = "Results for: " + query + "\n\n"
        for point in result.points:
            text += "------ Chunk -----\n" + point.payload["document"] + "\n\n"

        return text

    return find_in_memory