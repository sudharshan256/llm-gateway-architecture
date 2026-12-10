
import os
import asyncio
from dotenv import load_dotenv
from litellm import acompletion

load_dotenv()

ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")

MODEL = "cloudflare/@cf/meta/llama-3.3-70b-instruct-fp8-fast"


async def main():
    if not ACCOUNT_ID or not API_TOKEN:
        print("Missing Cloudflare credentials.")
        return

    try:
        response = await acompletion(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": "Reply with exactly: Cloudflare connection successful."
                }
            ],
            api_key=API_TOKEN,
            api_base=(
                f"https://api.cloudflare.com/client/v4/accounts/"
                f"{ACCOUNT_ID}/ai/v1"
            ),
            max_tokens=30,
        )

        print("Cloudflare API connection successful!")
        print("Model response:", response.choices[0].message.content)

    except Exception as error:
        print("Cloudflare API test failed.")
        print("Error type:", type(error).__name__)
        print("Error:", error)


if __name__ == "__main__":
    asyncio.run(main())
