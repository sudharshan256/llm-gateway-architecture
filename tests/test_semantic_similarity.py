
from sentence_transformers import SentenceTransformer, util

print("Loading semantic model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Multiple reference examples for each category
reference_examples = {
    "simple": [
        "What is machine learning?",
        "Explain what an API is.",
        "Define a database in simple terms.",
        "What is the difference between AI and ML?",
        "Give me a short explanation of Python."
    ],

    "medium": [
        "Write a Python function to sort a list.",
        "Create a REST API endpoint using FastAPI.",
        "Fix this Python programming error.",
        "Implement user authentication in a web application.",
        "Write SQL queries to retrieve customer records."
    ],

    "complex": [
        "Design a scalable backend architecture for millions of users.",
        "Investigate why a distributed system fails under heavy traffic.",
        "Compare microservices and monolithic architectures for a growing platform.",
        "Optimize database performance for millions of concurrent requests.",
        "Design a fault-tolerant system with automatic provider failover.",
        "Analyze a complicated software failure and identify its root cause.",
        "Develop an architecture that minimizes latency and infrastructure costs."
    ]
}

# Prompts from our previous stress test
test_prompts = [
    "My application crashes whenever thousands of customers log in simultaneously.",
    "How can I prevent my service from collapsing during sudden traffic spikes?",
    "I want my website to remain responsive even when millions visit it.",
    "What architectural changes would help my platform grow globally?",
    "My database becomes extremely slow when multiple users access it.",
    "Explain how a restaurant manages orders during lunchtime rush.",
    "Write a romantic poem about the ocean.",
    "I have 10,000 files. How should I organize them efficiently?",
    "Compare monolithic and microservice approaches for a growing platform.",
    "The system works perfectly with five users but fails with fifty thousand. Find a solution.",
    "Can you make this application future-proof?",
    "How do I reduce the amount of time customers wait for my service?"
]

print("\nGenerating reference embeddings...")

# Generate embeddings for every reference example
reference_embeddings = {}

for category, examples in reference_examples.items():
    reference_embeddings[category] = model.encode(
        examples,
        convert_to_tensor=True
    )

print("Generating test prompt embeddings...")

prompt_embeddings = model.encode(
    test_prompts,
    convert_to_tensor=True
)

print("\n========== MULTI-EXAMPLE CLASSIFICATION ==========")

for prompt, prompt_embedding in zip(
    test_prompts,
    prompt_embeddings
):
    category_scores = {}

    for category, embeddings in reference_embeddings.items():

        similarities = util.cos_sim(
            prompt_embedding,
            embeddings
        )

        # Average similarity across the category examples
        category_scores[category] = similarities.mean().item()

    predicted_category = max(
        category_scores,
        key=category_scores.get
    )

    print("\n----------------------------------------")
    print(f"Prompt: {prompt}")
    print(f"Predicted category: {predicted_category}")

    for category, score in sorted(
        category_scores.items(),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"{category:10}: {score:.4f}")

print("\n========== TEST COMPLETED ==========")
