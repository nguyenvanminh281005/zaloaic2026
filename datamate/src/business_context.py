from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_PREAMBLE_TITLE = "Nội dung đầu tài liệu"
_PLAIN_TEXT_TITLE = "Toàn bộ nội dung"


@dataclass
class BusinessContextSection:
    path: str
    content: str


def parse_business_context(text: str) -> List[BusinessContextSection]:
    lines = text.splitlines()
    headings = []
    stack: List[tuple[int, str]] = []
    path_counts: dict[str, int] = {}

    for index, line in enumerate(lines):
        match = _HEADING_RE.match(line)
        if not match:
            continue
        level, title = len(match.group(1)), match.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        parent = " > ".join(name for _, name in stack)
        path_key = f"{parent} > {title}" if parent else title
        path_counts[path_key] = path_counts.get(path_key, 0) + 1
        displayed_title = title if path_counts[path_key] == 1 else f"{title} [{path_counts[path_key]}]"
        stack.append((level, displayed_title))
        path = " > ".join(name for _, name in stack)
        headings.append((index, level, path))

    if not headings:
        content = text.strip()
        return [BusinessContextSection(_PLAIN_TEXT_TITLE, content)] if content else []

    sections: List[BusinessContextSection] = []
    if any(line.strip() for line in lines[: headings[0][0]]):
        preamble = "\n".join(lines[: headings[0][0]]).strip()
        sections.append(BusinessContextSection(_PREAMBLE_TITLE, preamble))

    for index, (start, level, path) in enumerate(headings):
        end = len(lines)
        for next_start, next_level, _ in headings[index + 1 :]:
            if next_level <= level:
                end = next_start
                break
        content = "\n".join(lines[start + 1 : end]).strip()
        sections.append(BusinessContextSection(path, content))
    return sections


def business_context_toc(text: str) -> List[str]:
    return [section.path for section in parse_business_context(text)]


def read_business_context_section(text: str, section_path: str) -> Optional[BusinessContextSection]:
    selected = section_path.strip()
    return next(
        (section for section in parse_business_context(text) if section.path == selected),
        None,
    )
