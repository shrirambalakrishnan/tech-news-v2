from dotenv import load_dotenv
from .hackernews_helpers import filter_hackernews_stories, fetch_top_hackernews_links
from .classifier_v1 import classify_v1

load_dotenv()

def main() -> None:
    print("Hello from tech-news-v2!")

    hackernews_items = fetch_top_hackernews_links()
    classified_story_ids = classify_v1(hackernews_items)

    filtered_hackernews_items = filter_hackernews_stories(
        hackernews_items,
        classified_story_ids
    )

    print("filtered_hackernews_items = ")
    print(filtered_hackernews_items)
