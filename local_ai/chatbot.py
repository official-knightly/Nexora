"""A small offline intent classifier trained from local conversation examples."""

import ast
import hashlib
import json
import math
import operator
import os
import random
import re
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path


MODEL_VERSION = 2
MIN_CONFIDENCE = 0.18
ONLINE_TERMS = {
    "current", "forecast", "internet", "latest", "news", "price", "recent",
    "research", "search", "source", "sources", "today", "web", "weather",
}
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "for", "how",
    "i", "in", "is", "it", "me", "my", "of", "on", "or", "the", "to",
    "was", "what", "who", "you", "your",
}
BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def tokenize(text):
    return [
        word for word in re.findall(r"[a-z0-9]+", text.lower())
        if word not in STOP_WORDS
    ]


class LocalAssistant:
    def __init__(self, data_path=None, model_path=None):
        package_dir = Path(__file__).resolve().parent
        self.data_path = Path(data_path) if data_path else self._default_data_path(package_dir)
        self.model_path = Path(model_path) if model_path else self._default_model_path()

        raw_data = self.data_path.read_bytes()
        self.data_hash = hashlib.sha256(raw_data).hexdigest()
        self.data = json.loads(raw_data.decode("utf-8"))
        self.intents = self._validate_data(self.data)
        self.fallback_responses = self.data["fallback_responses"]
        self.model = None
        self._load_or_train()

    @staticmethod
    def _default_data_root():
        if os.name == "nt":
            data_root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        else:
            data_root = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
        return data_root / "Searchbot"

    @classmethod
    def _default_data_path(cls, package_dir):
        data_root = cls._default_data_root()
        data_root.mkdir(parents=True, exist_ok=True)
        user_data = data_root / "intents.json"
        if not user_data.exists():
            shutil.copyfile(package_dir / "data" / "intents.json", user_data)
        return user_data

    @classmethod
    def _default_model_path(cls):
        return cls._default_data_root() / "model.json"

    @staticmethod
    def _validate_data(data):
        intents = data.get("intents")
        fallback = data.get("fallback_responses")
        if not isinstance(intents, list) or not intents:
            raise ValueError("Training data must contain a non-empty 'intents' list.")
        if not isinstance(fallback, list) or not all(
            isinstance(item, str) and item.strip() for item in fallback
        ):
            raise ValueError("Training data must contain non-empty fallback responses.")

        by_tag = {}
        for intent in intents:
            tag = intent.get("tag")
            examples = intent.get("examples")
            responses = intent.get("responses")
            if not isinstance(tag, str) or not tag.strip() or tag in by_tag:
                raise ValueError("Every intent needs a unique, non-empty tag.")
            if not isinstance(examples, list) or not examples:
                raise ValueError(f"Intent '{tag}' needs at least one training example.")
            if not isinstance(responses, list) or not all(
                isinstance(item, str) and item.strip() for item in responses
            ):
                raise ValueError(f"Intent '{tag}' needs non-empty response strings.")
            if not all(isinstance(item, str) and item.strip() for item in examples):
                raise ValueError(f"Intent '{tag}' has an empty or invalid training example.")
            by_tag[tag] = intent
        if len(by_tag) < 2:
            raise ValueError("Training data must define at least two intents.")
        return by_tag

    def _load_or_train(self):
        if self.model_path.exists():
            try:
                cached = json.loads(self.model_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                print(f"Saved model could not be read; retraining local data: {error}")
            else:
                if (
                    isinstance(cached, dict)
                    and cached.get("version") == MODEL_VERSION
                    and cached.get("data_hash") == self.data_hash
                    and isinstance(cached.get("labels"), dict)
                    and set(cached["labels"]) == set(self.intents)
                    and isinstance(cached.get("vocabulary"), list)
                    and cached.get("document_count", 0) > 0
                ):
                    self.model = cached
                    return
                print("Saved model is outdated or invalid; retraining from local data.")
        self.train()

    def train(self):
        raw_data = self.data_path.read_bytes()
        self.data_hash = hashlib.sha256(raw_data).hexdigest()
        self.data = json.loads(raw_data.decode("utf-8"))
        self.intents = self._validate_data(self.data)
        self.fallback_responses = self.data["fallback_responses"]

        labels = {
            tag: {"documents": 0, "tokens": 0, "token_counts": {}}
            for tag in self.intents
        }
        vocabulary = set()
        document_count = 0

        for tag, intent in self.intents.items():
            counts = Counter()
            for example in intent["examples"]:
                words = tokenize(example)
                if not words:
                    continue
                counts.update(words)
                vocabulary.update(words)
                labels[tag]["documents"] += 1
                document_count += 1
            labels[tag]["tokens"] = sum(counts.values())
            labels[tag]["token_counts"] = dict(counts)

        if not document_count or not vocabulary:
            raise ValueError("The training file contains no usable examples.")

        self.model = {
            "version": MODEL_VERSION,
            "data_hash": self.data_hash,
            "document_count": document_count,
            "vocabulary": sorted(vocabulary),
            "labels": labels,
        }
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model_path.write_text(
            json.dumps(self.model, ensure_ascii=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return document_count

    def classify(self, text):
        words = [word for word in tokenize(text) if word in self.model["vocabulary"]]
        if not words:
            return None, 0.0

        vocabulary_size = len(self.model["vocabulary"])
        label_count = len(self.model["labels"])
        total_documents = self.model["document_count"]
        scores = {}
        for tag, stats in self.model["labels"].items():
            score = math.log(
                (stats["documents"] + 1) / (total_documents + label_count)
            )
            token_counts = stats["token_counts"]
            denominator = stats["tokens"] + vocabulary_size
            for word, frequency in Counter(words).items():
                probability = (token_counts.get(word, 0) + 1) / denominator
                score += frequency * math.log(probability)
            scores[tag] = score

        best_tag = max(scores, key=scores.get)
        max_score = scores[best_tag]
        weights = [math.exp(score - max_score) for score in scores.values()]
        confidence = 1.0 / sum(weights)
        return best_tag, confidence

    @staticmethod
    def _evaluate_math(node):
        if isinstance(node, ast.Expression):
            return LocalAssistant._evaluate_math(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if abs(node.value) > 1_000_000_000:
                raise ValueError("Number is too large.")
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPS:
            return UNARY_OPS[type(node.op)](LocalAssistant._evaluate_math(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in BIN_OPS:
            left = LocalAssistant._evaluate_math(node.left)
            right = LocalAssistant._evaluate_math(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("Exponent is too large.")
            result = BIN_OPS[type(node.op)](left, right)
            if not math.isfinite(result) or abs(result) > 1_000_000_000:
                raise ValueError("Result is too large.")
            return result
        raise ValueError("Only basic arithmetic is supported.")

    @classmethod
    def _calculate(cls, text):
        expression = text.lower().strip().rstrip(" ?")
        for prefix in ("calculate ", "what is ", "what's "):
            if expression.startswith(prefix):
                expression = expression[len(prefix):]
                break
        if not re.fullmatch(r"[0-9\s.+\-*/()%]+", expression):
            return None
        try:
            result = cls._evaluate_math(ast.parse(expression, mode="eval"))
        except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
            return None
        number = float(result)
        return str(int(number)) if number.is_integer() else f"{number:.8g}"

    def answer_locally(self, text):
        if not text.strip():
            return "I didn't catch that. Try saying or typing it another way."

        calculation = self._calculate(text)
        if calculation is not None:
            return calculation

        tag, confidence = self.classify(text)
        if tag is None or confidence < MIN_CONFIDENCE:
            return None
        terms = set(tokenize(text))
        if tag == "weather":
            return None
        local_calendar_query = tag == "date" and bool({"date", "day"} & terms)
        local_clock_query = tag == "time" and bool({"time", "clock"} & terms)
        if ONLINE_TERMS.intersection(terms) and not (
            local_calendar_query or local_clock_query
        ):
            return None
        if tag == "time":
            return "The local time is " + datetime.now().astimezone().strftime("%I:%M %p").lstrip("0") + "."
        if tag == "date":
            return "Today is " + datetime.now().astimezone().strftime("%A, %B %d, %Y").replace(" 0", " ") + "."
        return random.choice(self.intents[tag]["responses"])

    def respond(self, text):
        answer = self.answer_locally(text)
        if answer is not None:
            return answer
        return random.choice(self.fallback_responses)
