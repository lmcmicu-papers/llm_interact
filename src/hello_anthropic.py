import os
import sys
from anthropic import Anthropic

if api_key := os.environ.get("ANTHROPIC_API_KEY", None) is None:
    print(
        "Please specify a value for the environment variable: ANTHROPIC_API_KEY.",
        file=sys.stderr
    )
    sys.exit(1)

client = Anthropic()

message = client.messages.create(
    model="claude-opus-5-5",
    max_tokens=1000,
    messages=[
        {
            "role": "user",
            "content": ("What should I search for to find the latest developments in renewable "
                        "energy?"),
        }
    ],
)

for block in message.content:
    if block.type == "text":
        print(block.text)
