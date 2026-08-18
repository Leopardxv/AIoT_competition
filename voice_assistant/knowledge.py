"""Small, focused knowledge base for the BCI voice assistant."""
from __future__ import annotations

import json
import os

_KNOWLEDGE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge.json")

DEFAULT = {
    "怎么集中注意力": {
        "keywords": ["集中注意力", "专注", "清理环境", "手机干扰", "番茄", "短时专注", "多任务", "早睡", "少糖", "杂念"],
        "content": "# 怎么集中注意力\n\n清理环境，隔绝手机等干扰。\n拆分任务，短时专注（番茄 25 分钟）。\n一次只做一件事，拒绝多任务。\n早睡、少糖，维持精力稳定。\n杂念浮现时，拉回手头事情即可。",
    }
}


def _load_synced_knowledge():
    try:
        with open(_KNOWLEDGE_PATH, "r", encoding="utf-8") as handle:
            source = json.load(handle)
    except (OSError, ValueError, TypeError):
        return {}
    result = {}
    if not isinstance(source, dict):
        return result
    for key, entry in source.items():
        if isinstance(key, str) and isinstance(entry, dict):
            content, keywords = entry.get("content"), entry.get("keywords")
            if isinstance(content, str) and isinstance(keywords, list):
                result[key] = {"content": content, "keywords": [x for x in keywords if isinstance(x, str) and x]}
    return result


class KnowledgeBase:
    def __init__(self, knowledge=None):
        self._kb = knowledge or {**DEFAULT, **_load_synced_knowledge()}

    def search(self, query: str, top_k: int = 2) -> list:
        query = (query or "").lower()
        scored = []
        for title, entry in self._kb.items():
            score = sum(1 for keyword in entry["keywords"] if keyword.lower() in query)
            if score:
                scored.append((score, title, entry["content"]))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [(title, content) for _, title, content in scored[:top_k]]

    def get_all_topics(self):
        return list(self._kb.keys())

    def inject_prompt(self, query: str, base_prompt: str) -> str:
        matches = self.search(query, top_k=2)
        if not matches:
            return base_prompt
        knowledge_text = "\n\n".join(f"【{title}】\n{content}" for title, content in matches)
        return f"请参考以下专注力知识回答问题，回答简洁、实用。\n\n=== 参考知识 ===\n{knowledge_text}\n=== 知识结束 ===\n\n{base_prompt}"
