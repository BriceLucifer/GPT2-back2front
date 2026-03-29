from typing import Iterable


def format_instruction_example(
    instruction: str,
    response: str = "",
    input_text: str | None = None,
) -> str:
    parts = [
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.",
        "",
        "### Instruction:",
        instruction.strip(),
    ]

    if input_text:
        parts.extend(["", "### Input:", input_text.strip()])

    parts.extend(["", "### Response:", response])
    return "\n".join(parts)


def format_chat_prompt(messages: Iterable[dict[str, str]], system_prompt: str | None = None) -> str:
    parts: list[str] = []

    if system_prompt:
        parts.append(f"System: {system_prompt.strip()}")

    for message in messages:
        role = message["role"].strip().capitalize()
        content = message["content"].strip()
        parts.append(f"{role}: {content}")

    parts.append("Assistant:")
    return "\n".join(parts)
