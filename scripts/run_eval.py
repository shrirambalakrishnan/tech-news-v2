import sys
from dotenv import load_dotenv
from langfuse import get_client, Evaluation
from tech_news_v2.classifier_v3 import classify_v3, run_config_v3
from tech_news_v2.classifier_v2 import classify_v2, run_config_v2
from tech_news_v2.classifier_v1 import classify_v1
from tech_news_v2.classifier_v4 import classify_v4, run_config_v4
from tech_news_v2.classifier_v5 import classify_v5, run_config_v5

DATASET_V1_NAME = "hn-golden-v1.json"
DATASET_V2_NAME = "hn-golden-v2.json"

load_dotenv()
langfuse = get_client()

async def classify_task(*, item, **kwargs):
    match version:
        case "v1":
            print("running eval for classify_v1...")
            return classify_v1(item.input)
        case "v2":
            print("running eval for classify_v2...")
            return await classify_v2(item.input)
        case "v3":
            print("running eval for classify_v3...")
            return await classify_v3(item.input)
        case "v4":
            print("running eval for classify_v4...")
            return classify_v4(item.input)
        case "v5":
            print("running eval for classify_v5...")
            return classify_v5(item.input)
        case _:
            print("running eval for default - classify_v1...")
            return classify_v1(item.input)

def score_batch(*, input, output, expected_output, metadata):
    """Score a single run of a batch
    output is the array of stories returned by the agent
    expected_output is a answer key uploaded - { "101": True, "102": False }
    """

    output_item_ids_uniq = set(output)
    expected_output_item_ids = set()

    for key, value in expected_output.items():
        if value:
            expected_output_item_ids.add(key)

    true_positives = output_item_ids_uniq & expected_output_item_ids
    false_positives = output_item_ids_uniq - expected_output_item_ids
    false_negatives = expected_output_item_ids - output_item_ids_uniq

    return [
        Evaluation(name="tp", value=len(true_positives)),
        Evaluation(name="fp", value=len(false_positives)),
        Evaluation(name="fn", value=len(false_negatives)),
    ]

def score_run(*, item_results):
    totals = {"tp": 0, "fp": 0, "fn": 0}

    for result in item_results:
        for evaluation in result.evaluations:
            totals[evaluation.name] += evaluation.value

    tp = totals["tp"]
    fp = totals["fp"]
    fn = totals["fn"]

    if tp + fp > 0:
        precision = tp / (tp + fp)
    else:
        precision = 0.0

    if (tp + fn) > 0:
        recall = tp / (tp + fn)
    else:
        recall = 0.0

    return [
        Evaluation(name="precision", value=precision),
        Evaluation(name="recall", value=recall),
        Evaluation(name="batches_scored", value=len(item_results)),
    ]

def get_run_config():
    match version:
        case "v1":
            return {}
        case "v2":
            return run_config_v2()
        case "v3":
            return run_config_v3()
        case "v4":
            return run_config_v4()
        case "v5":
            return run_config_v5()
        case _:
            return {}


dataset = langfuse.get_dataset(DATASET_V2_NAME)
print("items count = ", len(dataset.items))
print("first batch = ", dataset.items[0].input)
print("first story = ", dataset.items[0].input[0])

version = sys.argv[1]
run_config = get_run_config()
print("run_config = ", run_config)

result = dataset.run_experiment(
    name=version,
    description=f"classify_{version} on dataset - {DATASET_V2_NAME}",
    task=classify_task,
    evaluators=[score_batch],
    run_evaluators=[score_run],
    max_concurrency=1,
    metadata=run_config,
)
print("====== result =====")
print(result.format())