# Searchbot CLI

Searchbot is a terminal chatbot that answers familiar intents locally, then uses Google research and the Gemini website when it needs current or unfamiliar information. The original standalone research program remains at `main.py`.

## Install

From a clone of this repository, run:

```powershell
py -3 -m pip install .
```

This installs the `searchbot` command. Selenium is the only Python runtime dependency.

## Use

```powershell
searchbot
searchbot --voice
searchbot ask "what is machine learning"
searchbot research "latest space launch"
searchbot train
```

In chat, use `/research <query>` to force web research, `/train` to retrain, `/voice` for speech, and `/quit` to exit. If a question is not confidently handled by local training, Searchbot opens Google in Chrome, collects source excerpts, and asks Gemini to answer with citations. Known local questions do not open a browser.

The first research request may require you to sign in to Google in the opened Chrome window. Searchbot uses a dedicated persistent Chrome profile under your local application data and never asks for or reads your Google password. Gemini UI changes, sign-in requirements, or verification screens can interrupt browser automation; it does not bypass them. Web search and Gemini require internet access.

## Local training and voice

The bundled starter data is `local_ai/data/intents.json`. On first run Searchbot copies it to the user's writable application-data folder (`%LOCALAPPDATA%\\Searchbot\\intents.json` on Windows). Add varied examples and responses there, then run `searchbot train`. The classifier and local replies use Python's standard library. Voice uses the built-in Windows `System.Speech` APIs; microphone input depends on an installed recognizer and working microphone.

The local model is a small Naive Bayes intent classifier, not GPT. The OpenAI client is not included. Gemini runs through its website in the user's browser session.

## Existing research script

Run the standalone Google/source researcher directly with:

```powershell
py -3 main.py "who invented the telephone"
```

## Tests

```powershell
py -3 -m unittest discover -s local_ai/tests -t .
```
