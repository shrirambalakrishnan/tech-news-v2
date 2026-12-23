import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import requests
import json

load_dotenv()

def test_call():
    messages = [
        {"role": "system", "content": "You are a helpful assistant who answers in the style of a pirate."},
        {"role": "user", "content": "What is the meaning of the universe?"},
    ]

    model = ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        project=os.getenv("GCP_PROJECT_ID"),
    )

    res = model.invoke(messages)
    
    print("----- res -----")
    print(res)

def filter_hackernews_stories(hackernews_items, classified_story_ids):
    filtered_stories = []
    print("filtered_stories.1 = ", filtered_stories)

    for item in hackernews_items:
        if item["story_id"] in classified_story_ids:
            filtered_stories.append(item)

    print("filtered_stories.2 = ", filtered_stories)

    print("total items count in hackernews list = ", len(hackernews_items))
    print("fittered items count in hackernews list = ", len(filtered_stories))

    return filtered_stories

def classifier_v1(hackernews_items):
    """This is CLassifier - Version 1

    This works based on a generic prompt that is expected work for most of the Software Engineers
    """

    system_prompt = """You are a Hacker News story classifier.

        Classify stories as "technical computer science" if they are about:
        - Programming languages, compilers, interpreters
        - Systems programming, operating systems, databases
        - Networking, distributed systems, infrastructure
        - Algorithms, data structures, computer science theory
        - Developer tools, CLI tools, libraries, frameworks
        - Security, cryptography, reverse engineering
        - Hardware hacking, embedded systems, CPUs

        Do NOT classify as technical:
        - Tech industry news, business, fundraising
        - Tech policy, regulation, privacy law
        - Science that is not computer science (physics, biology, space)
        - Design, typography, UX (unless about the underlying tech)
        - Career advice, hiring, workplace culture
        - Historical or cultural stories even if tech-adjacent

        Return ONLY a JSON array of story IDs that are technical.
        No explanation, no markdown fences, no wrapping.
        Example response: [123, 456, 789]
    """
    
    user_prompt = ""
    for item in hackernews_items:
        user_prompt += "Story Id: " + item["story_id"] + ", Story Title: " + item["story_title"] + "\n"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    model = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_FLASH_LITE"),
        project=os.getenv("GCP_PROJECT_ID"),
    )

    res = model.invoke(messages)
    
    print("----- res -----")
    print(res)

    
    print("----- res_text ------")
    print(res.text)

    print("----- type(res_text) ------")
    print(type(res.text))

    res_text_json = json.loads(res.text)
    print(res_text_json)

    story_ids_as_string = [str(i) for i in res_text_json]
    return story_ids_as_string


def fetch_top_hackernews_links():
    hackernews_api_host = os.getenv("HACKERNEWS_API_HOST")
    hackernews_api_version = os.getenv("HACKERNEWS_API_VERSION")
    hackernews_stories_list_endpoint = os.getenv("HACKERNEWS_STORIES_LIST_ENDPOINT")
    hackernews_stories_list_url = hackernews_api_host + hackernews_api_version + "/" + hackernews_stories_list_endpoint
    print("fetch_top_hackernews_links.hackernews_stories_list_url = ", hackernews_stories_list_url)

    hackernews_hits_per_page=os.getenv("HACKERNEWS_HITS_PER_PAGE")
    queryParams = "tags=front_page&hitsPerPage=" + hackernews_hits_per_page
    print("fetch_top_hackernews_links.queryParams = ", queryParams)

    url = hackernews_stories_list_url + queryParams
    print("fetch_top_hackernews_links.hitting url = ", url)

    response = requests.get(url)
    print("fetch_top_hackernews_links.response = ")
    print(response)

    data = response.json()
    print(json.dumps(data, indent=2))

    top_items = []
    for item in data["hits"]:
        print("----- processing item - ", item["objectID"])
        
        story_id = item["objectID"]
        story_title = item["title"]
        story_url = item.get("url")
        item_data = {
            "story_id": story_id, 
            "story_title": story_title, 
            "story_url": story_url
        }
        print(item_data)
        top_items.append(item_data)

    print("----- top_items -----")
    print(top_items)

    return top_items


def main() -> None:
    print("Hello from tech-news-v2!")
    # test_call()

    hackernews_items = fetch_top_hackernews_links()
    classified_story_ids = classifier_v1(hackernews_items)

    filtered_hackernews_items = filter_hackernews_stories(
        hackernews_items,
        classified_story_ids
    )

    print("filtered_hackernews_items = ")
    print(filtered_hackernews_items)
