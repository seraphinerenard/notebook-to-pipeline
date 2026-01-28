"""AI-powered documentation generation using Claude."""

from __future__ import annotations

from anthropic import Anthropic


def document_module(module_code: str, api_key: str) -> str:
    """Add docstrings and type hints to a module using Claude.

    Args:
        module_code: Source code of the module.
        api_key: Anthropic API key.

    Returns:
        Module code with added docstrings and type hints.
    """
    client = Anthropic(api_key=api_key)

    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=4096,
        messages=[
            {
                "role": "user",
                "content": (
                    "Add comprehensive Google-style docstrings and type hints to this Python module. "
                    "Return ONLY the updated code with no explanation or markdown fences.\n\n"
                    f"{module_code}"
                ),
            }
        ],
    )

    return message.content[0].text


def generate_readme(
    analysis_summary: str,
    module_names: list[str],
    api_key: str,
) -> str:
    """Generate a project README using Claude.

    Args:
        analysis_summary: Summary of the notebook analysis.
        module_names: Names of the generated pipeline modules.
        api_key: Anthropic API key.

    Returns:
        Generated README content in Markdown.
    """
    client = Anthropic(api_key=api_key)

    modules_str = ", ".join(module_names)
    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=4096,
        messages=[
            {
                "role": "user",
                "content": (
                    "Generate a concise README.md for an ML pipeline project that was "
                    "auto-generated from a notebook. Include sections: Overview, Installation, "
                    "Usage, Project Structure, and Modules.\n\n"
                    f"Analysis: {analysis_summary}\n"
                    f"Modules: {modules_str}\n\n"
                    "Return ONLY the markdown content."
                ),
            }
        ],
    )

    return message.content[0].text
