"""Command-line entry point for the offline assistant."""

import argparse

from .chatbot import LocalAssistant
from .voice import VoiceError, listen_once, speak


HELP = """Commands:
  /help       Show this help
  /voice      Switch to microphone input and spoken replies
  /text       Switch to typed input and text replies
  /speak on   Speak replies while using text input
  /speak off  Stop speaking replies
  /train      Retrain from local_ai/data/intents.json
  /quit       Exit

You can also ask simple arithmetic questions such as: calculate 12 * 8
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline local chatbot")
    parser.add_argument(
        "--voice",
        action="store_true",
        help="start with microphone input and spoken replies",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="train the local classifier from the bundled examples and exit",
    )
    args = parser.parse_args(argv)

    assistant = LocalAssistant()
    if args.train:
        count = assistant.train()
        print(f"Trained on {count} local examples across {len(assistant.intents)} intents.")
        return 0

    voice_mode = args.voice
    speak_replies = args.voice
    print("Offline assistant ready. Type /help for commands.")
    if voice_mode:
        print("Voice mode is on. Say 'exit' to quit or 'text mode' to switch.")
        try:
            speak("Offline assistant ready.")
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
            count = assistant.train()
            print(f"Retrained on {count} local examples.")
            continue

        answer = assistant.respond(question)
        print("AI:", answer)
        if speak_replies:
            try:
                speak(answer)
            except VoiceError as error:
                print(f"Voice output unavailable: {error}")
                speak_replies = False

    print("Goodbye.")
    return 0
