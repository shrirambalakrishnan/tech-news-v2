from dotenv import load_dotenv
import os
import json
from pathlib import Path
from langchain_google_genai import ChatGoogleGenerativeAI
from .profile_extractor import extract_profile, MAX_CHARS_PER_DOCUMENT, INTERESTS_PROFILE_VERSION

load_dotenv()
CLASSIFICATION_MODEL=os.getenv("GEMINI_FLASH_LITE")

def classify_v4(hackernews_items):
    profile = extract_profile()
    interests_text = ", ".join(profile["interests"])

    system_prompt = f"""You are a Hacker News story classifier that selects stories matching a specific reader's technical interests.

        The reader is interested in topics such as: {interests_text}

        Classify a story as relevant if its title indicates it covers one of these interests or a closely related technical topic. 
        Generalize sensibly from the profile - a listed interest implies adjacent subtopics within the same domain.
        But do NOT include stories that merely sit in the broad software industry without matching the reader's specific interests.

        Do NOT classify as relevant, unless the story is clearly about one of the reader's interests:
        - Tech industry news, business, fundraising, or hiring
        - Tech policy, regulation, or privacy law
        - Science that is not computer science (physics, biology, space)
        - General-interest or cultural stories, even if tech-adjacent
        - Topics outside the reader's interests above

        Return ONLY a JSON array of story IDs that are relevant.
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
        model=CLASSIFICATION_MODEL,
        project=os.getenv("GCP_PROJECT_ID"),
    )

    res = model.invoke(messages)
    
    print("----- res -----")
    print(res)

    
    print("----- res_text ------")
    print(res.text)

    res_text_json = json.loads(res.text)
    print(res_text_json)

    story_ids_as_string = [str(i) for i in res_text_json]
    return story_ids_as_string

def run_config_v4():
    return {
        "classifier_version": "v4",
        "classification_model": CLASSIFICATION_MODEL,
        "max_chars_per_document": MAX_CHARS_PER_DOCUMENT,
        "interests_profile_version": INTERESTS_PROFILE_VERSION,
    }





