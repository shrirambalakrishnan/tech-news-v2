import os
import requests
import json

def filter_hackernews_stories(hackernews_items, classified_story_ids):
    filtered_stories = []
    # print("filtered_stories.1 = ", filtered_stories)

    for item in hackernews_items:
        if item["story_id"] in classified_story_ids:
            filtered_stories.append(item)

    # print("filtered_stories.2 = ", filtered_stories)

    print("total items count in hackernews list = ", len(hackernews_items))
    print("fittered items count in hackernews list = ", len(filtered_stories))

    return filtered_stories

def fetch_top_hackernews_links():
    hackernews_api_host = os.getenv("HACKERNEWS_API_HOST")
    hackernews_api_version = os.getenv("HACKERNEWS_API_VERSION")
    hackernews_stories_list_endpoint = os.getenv("HACKERNEWS_STORIES_LIST_ENDPOINT")
    hackernews_stories_list_url = hackernews_api_host + hackernews_api_version + "/" + hackernews_stories_list_endpoint
    # print("fetch_top_hackernews_links.hackernews_stories_list_url = ", hackernews_stories_list_url)

    hackernews_hits_per_page=os.getenv("HACKERNEWS_HITS_PER_PAGE")
    queryParams = "tags=front_page&hitsPerPage=" + hackernews_hits_per_page
    # print("fetch_top_hackernews_links.queryParams = ", queryParams)

    url = hackernews_stories_list_url + queryParams
    # print("fetch_top_hackernews_links.hitting url = ", url)

    response = requests.get(url)
    # print("fetch_top_hackernews_links.response = ")
    # print(response)

    data = response.json()
    # print(json.dumps(data, indent=2))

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
        # print(item_data)
        top_items.append(item_data)

    print("----- top_items -----")
    print(top_items)

    return top_items