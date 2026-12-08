"""Versioned prompt templates stored as files in ``prompts/``.

Chat templates use ``### system`` / ``### user`` section headers. Placeholders are ``{{name}}`` and
are substituted in a single pass, so answer or question text containing braces is left untouched.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from . import PROJECT_ROOT
from .hashing import sha256_bytes, sha256_text, canonical_json

PROMPT_DIR = PROJECT_ROOT / "prompts"
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
_SECTION = re.compile(r"^### (system|user|assistant)\s*$")


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    text: str
    sha256: str

    @property
    def placeholders(self) -> set:
        return set(_PLACEHOLDER.findall(self.text))

    def sections(self):
        sections, role, buf = [], None, []
        for line in self.text.splitlines():
            m = _SECTION.match(line)
            if m:
                if role is not None:
                    sections.append((role, "\n".join(buf).strip("\n")))
                role, buf = m.group(1), []
            else:
                buf.append(line)
        if role is not None:
            sections.append((role, "\n".join(buf).strip("\n")))
        if not sections:
            raise ValueError(f"template {self.name} has no ### sections")
        return sections

    def render_text(self, **values) -> str:
        return _render(self.text, self.placeholders, values)

    def render_messages(self, **values) -> list:
        return [{"role": role, "content": _render(content, self.placeholders, values)} for role, content in self.sections()]


def _render(text: str, expected: set, values: dict) -> str:
    if set(values) != expected:
        raise ValueError(f"placeholders {sorted(expected)} != values {sorted(values)}")
    return _PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), text)


def load_template(name: str, prompt_dir=None) -> PromptTemplate:
    path = Path(prompt_dir or PROMPT_DIR) / f"{name}.txt"
    data = path.read_bytes()
    return PromptTemplate(name=name, text=data.decode("utf-8"), sha256=sha256_bytes(data))


def load_prompts(cfg: dict, prompt_dir=None) -> dict:
    return {role: load_template(name, prompt_dir) for role, name in cfg["prompts"].items()}


def messages_sha256(messages: list) -> str:
    return sha256_text(canonical_json(messages))


def list_templates(prompt_dir=None):
    return [load_template(p.stem, prompt_dir) for p in sorted(Path(prompt_dir or PROMPT_DIR).glob("*.txt"))]
