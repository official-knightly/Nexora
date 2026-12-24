# Searchbot

This repository contains two separate tools.

## Web research

The original browser-based research script remains at `main.py`. It searches Google and other engines, reads result pages, and prints source links. It requires internet access, an installed browser, and Selenium:

```powershell
py -3 -m pip install -r requirements.txt
py -3 main.py "who invented the telephone"
```

Chrome is tried first. Edge and Firefox are fallback browsers.

## Offline chatbot

The separate `local_ai` package is a small offline chatbot trained from local intent examples:

```powershell
py -3 -m local_ai
py -3 -m local_ai --voice
py -3 -m local_ai --train
```

It uses Python's standard library and Windows' built-in speech APIs. It does not call OpenAI or another hosted model, and it is not GPT-level: it classifies familiar phrases and selects local responses. Edit `local_ai/data/intents.json` to add examples and responses, then retrain.

Run its tests with:

```powershell
py -3 -m unittest discover -s local_ai/tests -t .
```
