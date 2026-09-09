import csv
import json
import random

originalfile = "cc_amazon_meta_data.jsonl"
csvfile = "cc_sample_data.csv"
jsonfile = "cc_sample_data.json"

samplesize = 1000
excluded_categories = {"Shoes", "Jewelry"}
fields = set()
sample = []
eligible_count = 0
total_count = 0

with open(originalfile, "r", encoding="utf-8") as infile:
    for line in infile:
        record = json.loads(line)
        total_count += 1
        categories = record.get("categories", [])
        
        if any(category in excluded_categories for category in categories):
            continue

        fields.update(record.keys())
        eligible_count += 1
        
        if eligible_count <= samplesize:
            sample.append(record)
        else:
            r = random.randint(1, eligible_count)
            if r <= samplesize:
                sample[r - 1] = record

        if total_count % 100000 == 0:
            print(
                f"Scanned {total_count:,} lines... "
                f"Eligible records: {eligible_count:,}"
            )

with open(csvfile, "w", newline="", encoding="utf-8") as csvout, \
     open(jsonfile, "w", encoding="utf-8") as jsonout:

    writer = csv.DictWriter(csvout, fieldnames=sorted(fields))
    writer.writeheader()
    jsonout.write("[\n")
    first = True

    for record in sample:
        writer.writerow(record)
        if not first:
            jsonout.write(",\n")
        json.dump(record, jsonout, ensure_ascii=False)
        first = False

    jsonout.write("\n]")

print(f"CSV file: {csvfile}")
print(f"JSON file: {jsonfile}")