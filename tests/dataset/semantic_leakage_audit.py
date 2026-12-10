
import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

DATASET_DIR = Path(__file__).parent
SOURCE = DATASET_DIR / "llm_gateway_dataset_1800_v3.jsonl"
OUTPUT = DATASET_DIR / "semantic_leakage_candidates.jsonl"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
THRESHOLD = 0.75

records = []

with SOURCE.open("r", encoding="utf-8-sig") as file:
    for line in file:
        if line.strip():
            records.append(json.loads(line))

prompts = [record["prompt"] for record in records]

print(f"Loading model: {MODEL_NAME}")
model = SentenceTransformer(MODEL_NAME)

print("Generating prompt embeddings...")
embeddings = model.encode(
    prompts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("Calculating pairwise similarities...")
similarities = embeddings @ embeddings.T

candidates = []

for i in range(len(records)):
    for j in range(i + 1, len(records)):
        first = records[i]
        second = records[j]

        if first["split"] == second["split"]:
            continue

        score = float(similarities[i, j])

        if score >= THRESHOLD:
            candidates.append({
                "id_1": first["id"],
                "split_1": first["split"],
                "category_1": first["task_category"],
                "prompt_1": first["prompt"],
                "id_2": second["id"],
                "split_2": second["split"],
                "category_2": second["task_category"],
                "prompt_2": second["prompt"],
                "similarity": round(score, 4)
            })

candidates.sort(
    key=lambda item: item["similarity"],
    reverse=True
)

with OUTPUT.open("w", encoding="utf-8") as file:
    for candidate in candidates:
        file.write(json.dumps(candidate, ensure_ascii=False) + "\n")

print("\nSEMANTIC LEAKAGE AUDIT COMPLETED")
print("--------------------------------")
print(f"Records analysed: {len(records)}")
print(f"Cross-split candidate pairs: {len(candidates)}")
print(f"Similarity threshold: {THRESHOLD}")
print(f"Output: {OUTPUT}")
print("Original dataset was NOT modified.")
