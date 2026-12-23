import os
from langchain_google_genai import ChatGoogleGenerativeAI
import json

def classify_v1(hackernews_items):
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
