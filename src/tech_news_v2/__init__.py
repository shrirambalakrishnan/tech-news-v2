import sys
from dotenv import load_dotenv
from .hackernews_helpers import filter_hackernews_stories, fetch_top_hackernews_links
from .classifier_v1 import classify_v1
from .classifier_v2 import classify_v2, run_config_v2
from .classifier_v3 import classify_v3, run_config_v3
from .classifier_v4 import classify_v4, run_config_v4
from .classifier_v5 import classify_v5, run_config_v5
import asyncio

load_dotenv()

version = sys.argv[1]

async def run():
    hackernews_items = fetch_top_hackernews_links()
    classified_story_ids = []
    run_config = {}

    match version:
        case "v1":
            print("===== Executing branch - v1 =====")
            classified_story_ids = classify_v1(hackernews_items)
        case "v2":
            print("===== Executing branch - v2 =====")
            classified_story_ids = await classify_v2(hackernews_items)
            run_config = run_config_v2()
        case "v3":
            print("===== Executing branch - v3 =====")
            classified_story_ids = await classify_v3(hackernews_items)
            run_config = run_config_v3()
        case "v4":
            print("===== Executing branch - v4 =====")
            classified_story_ids = classify_v4(hackernews_items)
            run_config = run_config_v4()
        case "v5":
            print("===== Executing branch - v5 =====")
            classified_story_ids = classify_v5(hackernews_items)
            run_config = run_config_v5()
        case _:
            classified_story_ids = classify_v1(hackernews_items)

    filtered_hackernews_items = filter_hackernews_stories(
        hackernews_items,
        classified_story_ids
    )

    print("run_config = ", run_config)

    print("filtered_hackernews_items = ")
    print(filtered_hackernews_items)


def main() -> None:
    print("Hello from tech-news-v2!")
    asyncio.run(run())
    