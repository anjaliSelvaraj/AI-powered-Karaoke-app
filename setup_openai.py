#!/usr/bin/env python3
"""Configure OpenAI Whisper API credentials for the karaoke app."""

import getpass
import os

from dotenv import load_dotenv
from openai import OpenAI


def setup_openai_api():
    print("OpenAI Whisper API setup")
    print("API usage may incur charges.")

    env_file = os.path.join(os.path.dirname(__file__), ".env")
    load_dotenv(env_file)
    existing_key = os.getenv("OPENAI_API_KEY")
    if existing_key and input("An API key is already configured. Replace it? (y/N): ").lower().strip() != "y":
        print("Setup cancelled.")
        return

    api_key = getpass.getpass("Enter your OpenAI API key: ").strip()
    if not api_key:
        raise ValueError("No API key provided.")

    print("Checking API key...")
    OpenAI(api_key=api_key).models.list()

    with open(env_file, "w", encoding="utf-8") as env:
        env.write(f"OPENAI_API_KEY={api_key}\n")
        env.write("USE_OPENAI_API=true\n")

    print(f"API key saved to {env_file}")
    print("Restart the web server to use OpenAI transcription.")


if __name__ == "__main__":
    setup_openai_api()
