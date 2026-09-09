import csv
import json

originalfile = "cc_amazon_meta_data.jsonl"
csvfile = "cc_amazon_meta_data.csv"
jsonfile = "cc_amazon_meta_data.json"

fields = set()

with open(originalfile, "r", encoding="utf-8") as infile:
    for line in infile:
        fields.update(json.loads(line).keys())

print("Finished scanning fields.")
print("Converting records...")

count = 0

with open(originalfile, "r", encoding="utf-8") as infile, \
     open(csvfile, "w", newline="", encoding="utf-8") as csvout, \
     open(jsonfile, "w", encoding="utf-8") as jsonout:

    writer = csv.DictWriter(csvout, fieldnames=sorted(fields))
    writer.writeheader()

    jsonout.write("[\n")
    first = True

    for line in infile:
        record = json.loads(line)
        writer.writerow(record)

        if not first:
            jsonout.write(",\n")
        json.dump(record, jsonout, ensure_ascii=False)
        first = False

        count += 1
        if count % 100000 == 0:
            print(f"Processed {count:,} lines...")

    jsonout.write("\n]")

print(f"Done! Total lines processed: {count:,}")