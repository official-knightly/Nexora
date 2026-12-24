"""Installable command-line entry point for Searchbot."""

import argparse

from main import research as google_research

from .chatbot import LocalAssistant
from .gemini_web import GeminiWebClient, GeminiWebError
from .voice import VoiceError, listen_once, speak


HELP = """Commands:
  /help              Show this help
  /voice             Switch to microphone input and spoken replies
  /text              Switch to typed input
  /speak on|off      Turn spoken replies on or off
  /research <query>  Search Google and ask Gemini, even for a known topic
  /train             Retrain from local_ai/data/intents.json
  /quit              Exit

Unrecognized questions are researched with Google and sent to Gemini in Chrome.
Simple arithmetic is handled locally.
"""


class SearchBot:
    def __init__(self, assistant=None, researcher=None, gemini_factory=None):
        self.assistant = assistant or LocalAssistant()
        self.researcher = researcher or google_research
        self.gemini_factory = gemini_factory or GeminiWebClient
        self.gemini = None

    def answer(self, question, force_research=False):
        if not force_research:
            local_answer = self.assistant.answer_locally(question)
            if local_answer is not None:
                return "Local", local_answer

        print("Not confident from local training; searching Google and asking Gemini...")
        if self.gemini is None:
            self.gemini = self.gemini_factory()

        try:
            driver = self.gemini.driver
        except GeminiWebError as error:
            print(f"Gemini browser unavailable: {error}")
            context = self.researcher(question, None)
            return "Google research only", context

        context = self.researcher(question, driver)
        try:
            return "Gemini", self.gemini.answer(question, context)
        except GeminiWebError as error:
            print(f"Gemini unavailable: {error}")
            return "Google research only", context

    def train(self):
        return self.assistant.train()

    def close(self):
        if self.gemini is not None:
            self.gemini.close()


def _print_answer(bot, question, force_research=False, speak_replies=False):
    label, answer = bot.answer(question, force_research=force_research)
    print(f"{label}: {answer}")
    if speak_replies:
        try:
            speak(answer)
        except VoiceError as error:
            print(f"Voice output unavailable: {error}")
            return False
    return True


def _chat(bot, voice_mode=False):
    speak_replies = voice_mode
    print("Searchbot ready. Type /help for commands.")
    if voice_mode:
        print("Voice mode is on. Say 'exit' to quit or 'text mode' to switch.")
        try:
            speak("Searchbot ready.")
        except VoiceError as error:
            print(f"Voice output unavailable: {error}")
            voice_mode = False
            speak_replies = False

    while True:
        if voice_mode:
            try:
                question = listen_once()
            except VoiceError as error:
                print(f"Voice input unavailable: {error}")
                print("Switching to typed input.")
                voice_mode = False
                speak_replies = False
                continue
            print("You:", question)
        else:
            try:
                question = input("\nYou: ").strip()
            except EOFError:
                print()
                break

        command = question.strip().lower()
        if command in ("/quit", "quit", "exit", "stop listening"):
            break
        if command in ("text mode", "switch to text") and voice_mode:
            voice_mode = False
            speak_replies = False
            print("Switched to typed input.")
            continue
        if command == "/help":
            print(HELP)
            continue
        if command == "/voice":
            voice_mode = True
            speak_replies = True
            print("Voice mode is on. Say 'exit' to quit or 'text mode' to switch.")
            continue
        if command == "/text":
            voice_mode = False
            speak_replies = False
            print("Switched to typed input.")
            continue
        if command == "/speak on":
            speak_replies = True
            print("Spoken replies are on.")
            continue
        if command == "/speak off":
            speak_replies = False
            print("Spoken replies are off.")
            continue
        if command == "/train":
            count = bot.train()
            print(f"Retrained on {count} local examples.")
            continue
        if command.startswith("/research "):
            query = question.split(maxsplit=1)[1].strip()
            if query:
                _print_answer(bot, query, force_research=True, speak_replies=speak_replies)
            else:
                print("Usage: /research <query>")
            continue

        _print_answer(bot, question, speak_replies=speak_replies)

    print("Goodbye.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="searchbot",
        description="A local chatbot with Google research and Gemini web fallback.",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help="start chat with microphone input and spoken replies",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="retrain the local model and exit (legacy alias for 'train')",
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("chat", help="start an interactive chat")
    subparsers.add_parser("train", help="train the local model from its examples")
    ask_parser = subparsers.add_parser("ask", help="answer one question")
    ask_parser.add_argument("query", nargs="+")
    research_parser = subparsers.add_parser(
        "research",
        help="force Google research and ask Gemini",
    )
    research_parser.add_argument("query", nargs="+")
    args = parser.parse_args(argv)

    bot = SearchBot()
    try:
        if args.train or args.command == "train":
            count = bot.train()
            print(f"Trained on {count} local examples.")
            return 0
        if args.command in ("ask", "research"):
            question = " ".join(args.query)
            _print_answer(
                bot,
                question,
                force_research=args.command == "research",
            )
            return 0
        _chat(bot, voice_mode=args.voice)
        return 0
    finally:
        bot.close()


if __name__ == "__main__":
    raise SystemExit(main())
