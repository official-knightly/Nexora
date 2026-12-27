"""Optional local GGUF inference. No hosted API or model download."""
import os
from pathlib import Path


class LLMUnavailable(RuntimeError):
    pass


class LocalLLM:
    def __init__(self):
        self.path = os.environ.get("SEARCHBOT_MODEL", "")
        self.model = None
        self.history = []

    @property
    def available(self):
        return bool(self.path)

    def answer(self, question):
        try:
            if self.model is None:
                if not Path(self.path).is_file():
                    raise LLMUnavailable("Set SEARCHBOT_MODEL to an existing GGUF file.")
                from llama_cpp import Llama
                self.model = Llama(model_path=self.path, n_ctx=2048, verbose=False)
            messages = [{"role": "system", "content": "You are Searchbot, a helpful assistant."}]
            messages.extend(self.history[-6:])
            messages.append({"role": "user", "content": question})
            result = self.model.create_chat_completion(messages=messages, max_tokens=512)
            answer = result["choices"][0]["message"]["content"]
            if not answer:
                raise LLMUnavailable("The model returned an empty answer.")
            self.history.extend([messages[-1], {"role": "assistant", "content": answer}])
            return answer
        except Exception as error:
            raise LLMUnavailable(str(error)) from error
