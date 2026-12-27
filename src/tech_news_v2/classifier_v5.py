from dotenv import load_dotenv
import os
from .profile_extractor import extract_profile, INTERESTS_PROFILE_VERSION
from google import genai

load_dotenv()
DECISION_MODEL=os.getenv("GEMINI_DECISION_2")
THRESHOLD=0.5

def get_input(interests):
    interests_text = ", ".join(interests)

    return f"""A reader wants Hacker News stories that match their technical interests.

    The reader is interested in topics such as: {interests_text}

    A story matches if its title indicates it covers one of these interests or a closely related technical topic.
    Generalize sensibly - a listed interest implies adjacent subtopics within the same domain.
    Stories that merely sit in the broad software industry do not match.

    These do not match, unless the story is clearly about one of the reader's interests:
    - Tech industry news, business, fundraising, or hiring
    - Tech policy, regulation, or privacy law
    - Science that is not computer science (physics, biology, space)
    - General-interest or cultural stories, even if tech-adjacent
    - Topics outside the reader's interests above
    """

def get_questions(hackernews_items):
    questions = {}
    for item in hackernews_items:
        questions[item["story_id"]] = {
            "type": "noul",
            "instructions": f"Does the story titled \"{item["story_title"]}\" match the reader's interests?"
        }

    return questions

def get_probabilties(hackernews_items):
    profile = extract_profile()

    client = genai.Client(
        vertexai=True,
        project=os.getenv("GCP_PROJECT_ID"),
        location=os.getenv("GOOGLE_CLOUD_LOCATION"),
    )

    res = client.decisions.create(
        model=DECISION_MODEL,
        input=get_input(profile["interests"]),
        questions=get_questions(hackernews_items),
    )

    print("------------- res -------------------")
    print(res.model_dump_json(indent=2, exclude_none=True))

    print("------------- res.usage -------------")
    print(res.usage)

    answers_to_questions = {}
    for story_id, answer in res.answers.items():
        answers_to_questions[story_id] = answer.noul

    print("answers_to_questions = ", answers_to_questions)

    return answers_to_questions

def select_stories(answers_to_questions):
    selected_story_ids = []

    for story_id, answer_probability in answers_to_questions.items():
        if answer_probability >= THRESHOLD:
            selected_story_ids.append( story_id )

    print("selected_story_ids = ", selected_story_ids)
    return selected_story_ids

def classify_v5(hackernews_items):
    answers_to_questions = get_probabilties(hackernews_items)
    selected_story_ids = select_stories(answers_to_questions)
    
    return selected_story_ids

def run_config_v5():
    return {
        "classifier_version": "v5",
        "decision_model": DECISION_MODEL,
        "threshold": THRESHOLD,
        "interests_profile_version": INTERESTS_PROFILE_VERSION,
    }