"""Dependency-free output formatting, shared by inference and evaluation."""

from collections.abc import Sequence


def format_choice_output(prompt: str, output: str, *, labels: Sequence[str], finished: bool) -> str:
    """Reduce a complete, unambiguous option echo to its label.

    Pass the final user prompt and the labels of the displayed options. Set
    finished only when generation ended normally. Unrecognized text, including
    a truncated response, is returned unchanged. No answer key is needed.
    """
    if finished is not True or isinstance(labels, (str, bytes)) or len(set(labels)) != len(labels):
        return output
    text = output.strip()
    if text in labels:
        return output
    label, separator, value = text.partition(") ")
    if not separator or label not in labels or not value.strip():
        return output
    # A fragment, repeated option, explanation or conflicting label is ambiguous.
    matches = [
        line.strip() for line in prompt.splitlines() if line.strip().startswith(label + ") ")
    ]
    return label if matches == [text] else output
