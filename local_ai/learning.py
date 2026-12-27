"""Small persistent local knowledge store taught and approved by the user.

This is retrieval memory, not a remotely hosted model. Entries stay on this
computer and are only added explicitly with /teach or /remember.
"""

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path


def _tokens(value):
    return set(re.findall(r"[a-z0-9]+", value.lower()))


def _normalise(value):
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


class LocalKnowledge:
    VERSION = 1
    MAX_QUESTION = 400
    MAX_ANSWER = 8000

    def __init__(self, path=None):
        if path is None:
            if os.name == "nt":
                root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
            else:
                root = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
            path = root / "Searchbot" / "knowledge.json"
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.entries = self._load()

    def _load(self):
        if not self.path.exists():
            self.entries = []
            self._save()
            return self.entries

        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not read local knowledge file: {error}") from error

        if not isinstance(payload, dict) or payload.get("version") != self.VERSION:
            raise ValueError("Local knowledge file has an unsupported format.")
        entries = payload.get("entries")
        if not isinstance(entries, list):
            raise ValueError("Local knowledge file must contain an entries list.")

        clean = []
        for item in entries:
            if not isinstance(item, dict):
                continue
            question = item.get("question")
            answer = item.get("answer")
            if (
                isinstance(question, str)
                and question.strip()
                and isinstance(answer, str)
                and answer.strip()
            ):
                clean.append({
                    "question": question.strip(),
                    "answer": answer.strip(),
                    "updated_at": str(item.get("updated_at", "")),
                })
        self.entries = clean
        return clean

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": self.VERSION, "entries": self.entries}
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.path)

    def answer(self, question):
        query = _normalise(question)
        query_tokens = _tokens(question)
        if not query or len(query_tokens) < 2:
            return None

        best_score = 0.0
        best_answer = None
        for item in self.entries:
            saved_question = item["question"]
            if query == _normalise(saved_question):
                return item["answer"]

            saved_tokens = _tokens(saved_question)
            if not saved_tokens:
                continue
            overlap = len(query_tokens & saved_tokens)
            if not overlap:
                continue
            precision = overlap / len(query_tokens)
            recall = overlap / len(saved_tokens)
            score = (2 * precision * recall) / (precision + recall)
            if score > best_score:
                best_score = score
                best_answer = item["answer"]

        # Require a strong match to avoid returning an unrelated saved fact.
        return best_answer if best_score >= 0.78 else None

    def teach(self, question, answer):
        question = " ".join(str(question).split()).strip()
        answer = str(answer).strip()
        if not question or not answer:
            raise ValueError("Both a question and an answer are required.")
        if len(question) > self.MAX_QUESTION:
            raise ValueError(f"Question must be {self.MAX_QUESTION} characters or fewer.")
        if len(answer) > self.MAX_ANSWER:
            raise ValueError(f"Answer must be {self.MAX_ANSWER} characters or fewer.")
        if len(_tokens(question)) < 2:
            raise ValueError("Please provide a more specific question.")

        normalised = _normalise(question)
        entry = {
            "question": question,
            "answer": answer,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        for index, old in enumerate(self.entries):
            if _normalise(old["question"]) == normalised:
                self.entries[index] = entry
                self._save()
                return len(self.entries)

        self.entries.append(entry)
        self._save()
        # The local retrieval index is the entries list, so it is refreshed
        # immediately after every successful save.
        return len(self.entries)
