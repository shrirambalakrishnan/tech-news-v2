import os
import shutil
import json
from pathlib import Path
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from .helpers import uniq

def load_client():
    MEMORY = Path("qdrant_data").resolve()
    MEMORY_ENV = {
        "QDRANT_LOCAL_PATH": str(MEMORY), 
        "COLLECTION_NAME": "memory",
        "QDRANT_SEARCH_LIMIT": "1"
    }

    # shutil.rmtree(MEMORY, ignore_errors=True)
    
    parameters = {
        "transport": "stdio", 
        "command": "uvx", 
        "args": ["--python", "3.12.12", "mcp-server-qdrant@0.8.1"], 
        "env": MEMORY_ENV
    }
    client = MultiServerMCPClient({ "memory": parameters})

    return client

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
    # hackernews_items = [ hackernews_items[0] ]
    
    excerpts = []

    # Keep one session open for all searches. Tools from client.get_tools() start a new MCP server on every call.
    async with client.session("memory") as session:
        tools = await load_mcp_tools(session)
        memory_find = [tool for tool in tools if tool.name == "qdrant-find"][0]

        for item in hackernews_items:
            item_excerpts = await memory_find.ainvoke({
                "query": item["story_title"]
            })
            excerpts.append(item_excerpts)

    print("----- extracted excerpts -----")
    print(excerpts)

    excerpt_texts = []
    for item in excerpts:
        entries = json.loads( item[0]["text"])
        excerpt_texts.extend( entries[1:] )

    print("------ excerpt_texts -----")
    print(excerpt_texts)

    uniq_excerpt_text = uniq(excerpt_texts)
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