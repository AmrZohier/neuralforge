"""A small AI on this computer that helps word a paper. Nothing is sent anywhere else.

It talks to Ollama (https://github.com/ollama/ollama, MIT), which is installed separately.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Iterator

SERVER = "http://127.0.0.1:11434"
SUGGESTED = "qwen3:4b-instruct"
LARGEST = 10e9  # bytes. Anything bigger would crawl on an ordinary computer
RULES = """You help a researcher word a section of a machine learning paper.
Use only the facts you are given. Never invent a number, a result, a dataset detail or a comparison.
Never invent a citation or name a paper. Say nothing about what other work has or has not done, unless you end the sentence with [CITE: what is needed].
Where a fact is missing, write [TODO: what is missing].
If the facts say a difference could be luck, say so. Do not oversell.
Write plain, precise prose in the "we" form, in full paragraphs. Output only the section's text: no heading, list, table or remark."""


class Unavailable(Exception):
    """The message says what the user can do about it."""


def find_model() -> str:
    """The best installed model for writing: small, general and tuned to follow instructions."""
    try:
        with urllib.request.urlopen(f"{SERVER}/api/tags", timeout=3) as answer:
            models = json.load(answer)["models"]
    except OSError:
        raise Unavailable("The writing assistant needs Ollama, a free program that runs AI models on this computer. Start it, or install it "
                          "from ollama.com.") from None
    fit = [m for m in models if m["size"] < LARGEST and not re.search("embed|code|cloud", m["name"])]
    if not fit:
        raise Unavailable(f"Ollama is running but has no small writing model. To get one (2.5 GB), run: ollama pull {SUGGESTED}")
    return min(fit, key=lambda m: ("instruct" not in m["name"], m["size"]))["name"]


def write(model: str, section: str, purpose: str, facts: str, current: str = "", *, gpu_busy: bool = False) -> Iterator[str]:
    """Yield the section piece by piece. With `gpu_busy` it runs on the processor, so it can't take memory from a training run."""
    task = f"Facts:\n{facts}\n\nWrite the {section} section, in 120 to 250 words. Its purpose: {purpose}"
    if current.strip():
        task += f"\n\nThe author's current text follows. Improve it and keep what it says:\n{current.strip()}"
    options = {"temperature": 0.3, "num_ctx": 8192, "num_predict": 700} | ({"num_gpu": 0} if gpu_busy else {})
    body = {"model": model, "messages": [{"role": "system", "content": RULES}, {"role": "user", "content": task}], "stream": True, "think": False,
            "keep_alive": "2m", "options": options}
    request = urllib.request.Request(f"{SERVER}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=300) as answer:
            for line in answer:
                piece = json.loads(line)
                if "error" in piece:
                    raise Unavailable(f"Ollama stopped: {piece['error']}")
                yield piece["message"]["content"]
    except urllib.error.HTTPError as e:
        raise Unavailable(f"Ollama refused: {e.read().decode(errors='replace')[:200]}") from None
    except OSError as e:
        raise Unavailable(f"Lost contact with Ollama: {e}") from None
