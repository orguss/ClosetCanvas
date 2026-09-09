# dataset_augmenter.py
# Temporary file to check the cc_sample_data.json

# Check to see if all 1000 items have large as a value under the "image" key for all values. If not, print out the item id and the image value.

import json

with open("data/cc_sample_data.json", "r") as f:
    data = json.load(f)
    
errors = 0

for item in data:
    asin = item.get("parent_asin")

    if "images" not in item:
        print(f"{asin}: missing 'images' key")
        errors += 1
        continue

    for image in item["images"]:
        if "large" not in image:
            print(f"{asin}: image is missing 'large' key")
            errors += 1

if errors == 0:
    print("No missing values")