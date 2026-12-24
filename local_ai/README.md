# Searchbot chat package

Use the installable `searchbot` command for chat, training, and Google/Gemini fallback. See the repository README for installation and commands.

The local classifier is a small Naive Bayes intent model, not a GPT-style language model. On first run, the bundled `data/intents.json` is copied to the user's writable application data folder; edit that copy and run `searchbot train`. The trained model cache is kept beside the user's training data. Unrecognized or time-sensitive questions can be researched with Google and sent to Gemini through the user's manually signed-in Chrome profile.

Voice input and output use Windows' built-in `System.Speech` APIs. No OpenAI API key or third-party speech package is used.
