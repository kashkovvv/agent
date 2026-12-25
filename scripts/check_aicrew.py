"""Send a streaming test request to AICrew."""

import os

from openai import DefaultHttpxClient, OpenAI


def main() -> None:
    api_key = os.environ.get("AICREW_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set AICREW_API_KEY before running this script.")

    with (
        OpenAI(
            base_url="https://aicrew.fun/v1",
            api_key=api_key,
            http_client=DefaultHttpxClient(trust_env=False),
        ) as client,
        client.chat.completions.create(
            model="think",
            messages=[{"role": "user", "content": "Hello!"}],
            stream=True,
        ) as stream,
    ):
        for chunk in stream:
            if chunk.choices:
                print(chunk.choices[0].delta.content or "", end="", flush=True)
    print()


if __name__ == "__main__":
    main()
