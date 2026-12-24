# Offline Local Assistant

This is a small offline chatbot project built with Python's standard library. It trains a multinomial Naive Bayes text classifier from `data/intents.json`, saves the model to `data/model.json`, and can use Windows' built-in speech recognition and speech synthesis.

It is **not GPT**: it does not generate open-ended language or know facts beyond its local examples and built-in features. The OpenAI Python package is intentionally not included because it is only a client for OpenAI's hosted service and requires an API key and internet access.

## Run

From the workspace folder:

```powershell
py -3 -m local_ai
```

Start with microphone input and spoken replies:

```powershell
py -3 -m local_ai --voice
```

Voice uses the installed Windows `System.Speech` recognizer and voices. Speech input needs a working microphone and the installed recognizer supports English (US) on this computer. If voice input is unavailable, the app switches back to typed input.

## Train it with local data

Edit `data/intents.json`. Add a new intent with a unique `tag`, several varied `examples`, and one or more `responses`. Retrain with:

```powershell
py -3 -m local_ai --train
```

The assistant also detects changes to the training file and retrains the local model on the next launch. `/train` retrains during a chat.

## Chat commands

- `/help` shows commands.
- `/voice` switches to microphone input and spoken replies.
- `/text` switches to typed input.
- `/speak on` and `/speak off` control spoken replies in text mode.
- `/train` retrains from the local examples.
- `/quit` exits.

Basic arithmetic is evaluated locally with a restricted parser; Python expressions and arbitrary code are never evaluated.
