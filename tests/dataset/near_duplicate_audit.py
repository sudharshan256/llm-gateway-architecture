
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATASET_DIR = Path(__file__).parent

SOURCE = DATASET_DIR / "llm_gateway_dataset_1800_v3.jsonl"
OUTPUT = DATASET_DIR / "near_duplicate_candidates.jsonl"

THRESHOLD = 0.78

records = []

with SOURCE.open("r", encoding="utf-8-sig") as file:
    for line in file:
        if line.strip():
            records.append(json.loads(line))

prompts = [r["prompt"] for r in records]

vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    min_df=1,
    sublinear_tf=True,
)

matrix = vectorizer.fit_transform(prompts)

similarities = cosine_similarity(matrix)

candidates = []

for i in range(len(records)):
    for j in range(i + 1, len(records)):
        first = records[i]
        second = records[j]

        # Only investigate pairs crossing dataset splits.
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
                "similarity": round(score, 4),
            })

candidates.sort(
    key=lambda item: item["similarity"],
    reverse=True
)

with OUTPUT.open("w", encoding="utf-8") as file:
    for candidate in candidates:
        file.write(
            json.dumps(candidate, ensure_ascii=False) + "\n"
        )

print("NEAR-DUPLICATE AUDIT COMPLETED")
print("--------------------------------")
print(f"Records analysed: {len(records)}")
print(f"Cross-split candidate pairs: {len(candidates)}")
print(f"Similarity threshold: {THRESHOLD}")
print(f"Output: {OUTPUT}")
print("Original dataset was NOT modified.")
