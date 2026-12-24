import os
import shutil
import json
from pathlib import Path
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_mcp_adapters.tools import load_mcp_tools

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

def get_system_prompt_text():
    return f"""You are a Hacker News story classifier that selects stories matching a specific reader's technical interests.

        You are given a list of top Hacker News stories list. 
        
        Your task is to classify a story as relevant if its title indicates it will be relevant to the user.

        Tool you can make use of - qdrant-find. The qdrant-find tool searches documents the reader read, written and collected: 
        - READMEs from their repos
        - Blog posts written
        - Research papers read
        - Notes from blog posts read by the user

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

async def classify_v3(hackernews_items):
    client = load_client()
    print("load client - done.")
    
    # await load_profile_to_mem(client)
    # print("load_profile_to_mem - done.")

    async with client.session("memory") as session:
        tools = await load_mcp_tools(session)
        memory_find = [tool for tool in tools if tool.name == "qdrant-find"][0]

        model = ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_FLASH_LITE"),
            # model=os.getenv("GEMINI_FLASH"),
            project=os.getenv("GCP_PROJECT_ID"),
        )

        agent = create_agent(
            model=model,
            tools=[memory_find],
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

    res = result["messages"][-1]
    
    res_text_json = json.loads(res.text)
    print("res_text_json = ", res_text_json)

    print("~~~~~~~~~~~~~ res.usage_metadata ~~~~~~~~~~~~~")
    print(res.usage_metadata)

    print("~~~~~~~~~~~~~ res.response_metadata ~~~~~~~~~~~~~")
    print(res.response_metadata)
    
    story_ids_as_string = [str(i) for i in res_text_json]
    print("story_ids_as_string = ", story_ids_as_string)
    
    return story_ids_as_string