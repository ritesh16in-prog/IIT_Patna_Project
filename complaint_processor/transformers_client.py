import json
import os
import threading
from pathlib import Path

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "Qwen2.5-1.5B-Instruct"


def _resolve_model(name):
    path = Path(name)
    if not path.is_absolute() and (DEFAULT_MODEL_DIR.parent.parent / path).exists():
        return str(DEFAULT_MODEL_DIR.parent.parent / path)
    return name


class TransformersClient:
    """Run a local Hugging Face causal language model on the CPU."""

    def __init__(self, model_name=None, max_new_tokens=None, torch_threads=None):
        self.model_name = _resolve_model(model_name or os.getenv("HF_MODEL") or str(DEFAULT_MODEL_DIR))
        self.max_new_tokens = max_new_tokens or int(os.getenv("HF_MAX_NEW_TOKENS", "512"))
        self.torch_threads = torch_threads
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._lock = threading.Lock()

    def _load_model(self):
        with self._lock:
            if self._model is not None:
                return

            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise RuntimeError(
                    "Transformers inference requires torch and transformers. "
                    "Install the CPU dependencies described in README.md."
                ) from exc

            if self.torch_threads:
                torch.set_num_threads(self.torch_threads)
            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForCausalLM.from_pretrained(self.model_name)
            model.to("cpu")
            model.eval()
            self._model = model

    def _generate(self, prompt):
        self._load_model()
        if getattr(self._tokenizer, "chat_template", None):
            formatted_prompt = self._tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            formatted_prompt = prompt

        inputs = self._tokenizer(formatted_prompt, return_tensors="pt")
        input_length = inputs["input_ids"].shape[-1]
        with self._torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        return self._tokenizer.decode(
            output[0][input_length:],
            skip_special_tokens=True,
        ).strip()

    def generate_json(self, prompt, schema):
        schema_text = json.dumps(schema, ensure_ascii=False, indent=2)
        request = (
            prompt
            + "\n\nReturn exactly one JSON object matching this JSON Schema. "
            "Do not include markdown fences or any text outside the JSON object.\n"
            + schema_text
        )
        content = self._generate(request)
        start, end = content.find("{"), content.rfind("}")
        candidate = content[start : end + 1] if start != -1 and end > start else content
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "Transformers model returned invalid JSON: {}. Output started with: {!r}".format(exc, content[:200])
            ) from exc

    def generate_text(self, prompt):
        return self._generate(prompt)
