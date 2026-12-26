from dotenv import load_dotenv
import os
from pathlib import Path
import json
from langchain_google_genai import ChatGoogleGenerativeAI
from .helpers import uniq

INTERESTS_PROFILE_VERSION = "v1"
INTERESTS_PROFILE_JSON_FILE_PATH = Path(__file__).parent / f"interests_profile_{INTERESTS_PROFILE_VERSION}.json"
MAX_CHARS_PER_DOCUMENT=5000

load_dotenv()
EXTRACTION_MODEL=os.getenv("GEMINI_FLASH_LITE")

SOURCE_INSTRUCTIONS = {
    "notes": "These are the reader's own notes: links and ideas they saved. Every section heading is a likely interest, even with only one link under it. Return up to 25 interests.",
    "blogs": "These are blog posts the reader wrote or saved. Return up to 15 interests.",
    "readmes": "These are READMEs of the reader's own projects. Include the main languages and frameworks. Return up to 15 interests.",
    "papers": "These are research papers the reader studied. Return up to 10 interests, preferring broad topics over internal details.",
}

def extraction_system_prompt(source_type):
    general_rules = """You build a concise technical interest profile for a software developer from documents they collected.

        Identify the technical topics and domains they actually cover.

        Return a JSON object with exactly ONE field:
        - "interests": a flat array of specific technical interest keywords.
            - Go through the documents one by one. Every technical topic that has its own document must appear, even if only one document covers it.
            - Do NOT let the most common theme crowd out the smaller ones.
            - An interest can be a named technology or an area of work (e.g. "e2e testing", "game physics")
            - Do NOT use vague terms like "programming" or "software"

        Ground every statement only in what is explicitly present in the documents. 
        - Do not generalize beyond the provided documents or infer adjacent skills - if the documents only cover backend topics, do not mention frontend or full-stack. 

        Return ONLY the raw JSON object. No explanation, no markdown fences, no wrapping.
        Example response: 
        {
            "interests": ["LLVM", "WireGuard", "shader programming"]
        }
        """

    return general_rules + "\n\n About the documents presented: \n" + SOURCE_INSTRUCTIONS[source_type]

def write_profile_interests(profile):
    with open(INTERESTS_PROFILE_JSON_FILE_PATH, "w") as file:
        json.dump(profile, file, indent=2)

def read_profile_interests():
    with open(INTERESTS_PROFILE_JSON_FILE_PATH, "r") as file:
        return json.load(file)

def extract_profile():
    if INTERESTS_PROFILE_JSON_FILE_PATH.exists():
        print("interest profile already exists. returning existing profile...")
        return read_profile_interests()
    
    contents_by_source = fetch_contents_by_source()
    interests_by_source = {}
    for source_type in contents_by_source:
        print("===== extracting interests by source_type = ", source_type)
        interests_by_source[source_type] = extract_source_specific_interests(source_type, contents_by_source[source_type])

    merged_interests = merge_interests(interests_by_source)

    interest_profile_json = {
        "interests": merged_interests,
        "interests_by_source" : interests_by_source,
    }

    write_profile_interests(interest_profile_json)

    return interest_profile_json

def get_source_type(filename):
    if filename.startswith("note"):
        return "notes"
    elif filename.startswith("readme"):
        return "readmes"
    elif filename.startswith("blog"):
        return "blogs"
    else:
        return "papers"

def fetch_contents_by_source():
    contents = {"notes": "", "blogs": "", "readmes": "", "papers": ""}

    corpus_path = Path(__file__).parent / "corpus_processed"
    for file in sorted(corpus_path.glob("*")):
        file_source_type = get_source_type(file.name)
        print("----- loading file - ", file.name, "-- file_source_type = ", file_source_type)
        file_content = file.read_text()[:MAX_CHARS_PER_DOCUMENT]
        
        contents[file_source_type] += "\n\n" + "----------------- file content starts: " + file.name + "\n\n"
        contents[file_source_type] += file_content
        contents[file_source_type] += "\n\n" + "----------------- file content ends" + "\n\n"

    return contents

def extract_source_specific_interests(source_type, text):
    messages = [
        {"role": "system", "content": extraction_system_prompt(source_type)},
        {"role": "user", "content": text},
    ]

    print(f"extracting interest profile for type {source_type}...")
    model = ChatGoogleGenerativeAI(
        model=EXTRACTION_MODEL,
        project=os.getenv("GCP_PROJECT_ID"),
    )

    res = model.invoke(messages)
    interests = json.loads(res.text)["interests"]

    print("----- interests from", source_type, "-", interests)
    print(res.usage_metadata)

    return interests

def merge_interests(interests_by_source):
    merged = []
    
    for source_type in interests_by_source:
        current_source_type_interests = interests_by_source[source_type]
        merged.extend(current_source_type_interests)

    return uniq(merged)