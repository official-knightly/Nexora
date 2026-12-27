# Searchbot local AI package

The installable `searchbot` command provides an offline-first CLI with local intent classification, user-approved local knowledge, and an optional Google/Gemini browser fallback. See the repository README for installation and commands.

The local classifier is a small Naive Bayes model, not a GPT-style language model. On first run, the bundled `data/intents.json` is copied to the user's writable application-data folder. The classifier trains automatically when it first starts and retrains when that training file changes.

Use `/teach <question> => <answer>` to add a verified local fact, or `/remember` to save the last Gemini answer. Those entries are kept in a local `knowledge.json` file and become searchable immediately. Remote answers are not saved automatically.

Unrecognized or time-sensitive questions are researched with Google and passed to Gemini through the user's manually signed-in Chrome browser. No Gemini or OpenAI API key is required. Voice input and output use Windows' built-in `System.Speech` APIs.
