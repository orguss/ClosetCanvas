import json
impport os
from huggingface_hub import hf_hub_download

file_path = hf_hub_download(repo_id = "orguss/cc_data", filename = "cc_sample_data.json", repo_type = "dataset", token = os.environ.get("HF_TOKEN"))

with open(file_path, "r", encoding="utf-8") as f:
    data = json.load(f)
    print(f"Size of the dataset: {len(data)} items")
    