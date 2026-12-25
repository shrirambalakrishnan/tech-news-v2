import json
from dotenv import load_dotenv
from langfuse import get_client
from pathlib import Path

DATASET_PATH = Path(__file__).parent.parent / "dataset" / "hn-responses-labelled.json"
DATASET_V1_NAME = "hn-golden-v1.json"

load_dotenv()
print(get_client().auth_check())

langfuse = get_client()
all_stories = json.load(open(DATASET_PATH))

langfuse.create_dataset(name=DATASET_V1_NAME)

all_batches = []

start_index = 0
batch_size = 30
end_index = len(all_stories)
while start_index <= end_index:
  current_batch_start = start_index
  current_batch_end = current_batch_start + batch_size
  
  current_batch = all_stories[start_index:current_batch_end]
  all_batches.append(current_batch)
  
  start_index += batch_size

print("all_batches = ")
print(json.dumps(all_batches))

batch_iter = 1
for batch in all_batches:
  print("---- batch_iter = ", batch_iter)
  
  inputs = []
  expected_outputs = {}
  for item in batch:
    inputs.append({"story_id": str(item["story_id"]), "story_title": str(item["title"])})
    expected_outputs[str(item["story_id"])] = bool(item["label"])
  
  dataset_item = {
    "id": f"hn-golden-v1-batch-{batch_iter}",
    "input": inputs,
    "expected_output": expected_outputs
  }
  
  langfuse.create_dataset_item(
    dataset_name=DATASET_V1_NAME,
    id=dataset_item["id"],
    input=dataset_item["input"],
    expected_output=dataset_item["expected_output"],
  )

  print(dataset_item)

  batch_iter += 1