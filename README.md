# Searchbot CLI

Searchbot is an offline-first terminal assistant. Familiar questions are answered by its local Python model. When the model is unsure, Searchbot researches the question with Google and asks Gemini through the Gemini website in Chrome.

## Install

Clone the repository, open a terminal in its folder, and run:

```powershell
py -3 -m pip install .
```

This installs the `searchbot` command. Selenium is the only Python runtime dependency.

## Run

```powershell
searchbot
searchbot --voice
searchbot ask "what is machine learning"
searchbot research "latest space launch"
searchbot train
searchbot teach --question "What is my project called?" --answer "Searchbot"
```

In chat, use:

- `/help` for all commands.
- `/research <question>` to force Google research and Gemini.
- `/teach <question> => <answer>` to save a fact locally.
- `/remember` to save the last Gemini answer for future offline use.
- `/train` to rebuild the local intent model.
- `/status` to see the local training and saved-knowledge counts.
- `/voice`, `/text`, and `/speak on|off` for speech controls.
- `/quit` to exit.

## Local learning and automatic training

The starter training file is `local_ai/data/intents.json`. On first run, Searchbot copies it to the user's writable application-data folder (`%LOCALAPPDATA%\\Searchbot\\intents.json` on Windows). The local model trains automatically on first launch and retrains when it detects that the training file has changed.

Searchbot also keeps user-taught question-and-answer entries in a local `knowledge.json` file. Use `/teach` to add a verified answer or `/remember` to keep the most recent Gemini answer. The local knowledge index updates immediately after saving, so saved answers can be retrieved without opening a browser. Online answers are not silently saved as facts.

The classifier is a small Naive Bayes intent model, not a GPT-sized language model. Its training and knowledge files remain on the computer.

## Gemini browser fallback

When a question is unfamiliar, low-confidence, or needs current information, Searchbot opens Google in Chrome, gathers source excerpts, and sends the question and those excerpts to Gemini through the normal Gemini website. It does not use the Gemini API or require a Gemini API key. Searchbot does not use the OpenAI API or require an OpenAI API key.

The first request may require you to sign in to Google in the opened Chrome window. Searchbot uses a dedicated persistent Chrome profile under the user's local application data; it does not ask for or read your Google password. Browser verification screens, sign-in requirements, or Gemini website changes can interrupt automation. Searchbot does not bypass those checks. If Gemini cannot be opened, it attempts to return the Google research it can gather.

Web research and Gemini require an internet connection and an installed Chrome browser.

## Voice

Voice input and output use the built-in Windows `System.Speech` APIs. Microphone input depends on an installed recognizer and a working microphone. Voice mode is currently Windows-only.

## Existing research script

The original standalone researcher remains at `main.py`:

```powershell
py -3 main.py "who invented the telephone"
```

## Tests

```powershell
py -3 -m unittest discover -s local_ai/tests -t .
```
