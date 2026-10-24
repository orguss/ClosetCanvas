
import sys

import pyarrow.parquet as pq

PARQUET_FILE = sys.argv[1]
BATCH_SIZE = 50_000

required = ("thumb", "large", "hi_res")

parquet = pq.ParquetFile(PARQUET_FILE)

if "images" not in parquet.schema_arrow.names:
    raise ValueError("The Parquet file has no 'images' column.")

total = 0
valid = 0
invalid = 0
examples = []

for batch in parquet.iter_batches(
    batch_size=BATCH_SIZE,
    columns=["images"],
):
    for images in batch.column(0).to_pylist():
        row_number = total
        total += 1

        # Pass if at least one individual image has all 3 URLs.
        has_complete_image = (
            isinstance(images, (list, tuple))
            and any(
                isinstance(image, dict)
                and all(
                    isinstance(image.get(key), str)
                    and bool(image[key].strip())
                    for key in required
                )
                for image in images
            )
        )

        if has_complete_image:
            valid += 1
        else:
            invalid += 1
            if len(examples) < 20:
                examples.append(row_number)

print(f"Total records:   {total:,}")
print(f"Valid records:   {valid:,}")
print(f"Invalid records: {invalid:,}")

if examples:
    print(f"First invalid row indices (0-based): {examples}")

if invalid == 0:
    print("PASS: Every item has at least one complete image.")
else:
    print("FAIL: Some items have no single image with all 3 URLs.")
    sys.exit(1)
