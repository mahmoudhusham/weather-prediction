"""Thin Ollama client: health check + structured (JSON-schema constrained) chat with retries."""

from __future__ import annotations

import json
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from foresight.config import get_settings

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class _Cutoff(BaseModel):
    cutoff: str


_CUTOFF_PROMPT = (
    "What is the cutoff date of your training data? Answer with the month and year only, "
    "formatted YYYY-MM. If you do not know, answer 'unknown'."
)


class LLMClient:
    def __init__(self, host: str | None = None, model: str | None = None, client=None):
        s = get_settings()
        self.host = host or s.ollama_host
        self.model = model or s.ollama_model
        if client is None:
            import ollama

            client = ollama.Client(host=self.host)
        self._client = client

    def health_check(self) -> None:
        """Raise LLMError with a clear fix if Ollama is down or the model is not pulled."""
        try:
            listed = self._client.list()
        except Exception as e:
            raise LLMError(
                f"Cannot reach Ollama at {self.host} ({type(e).__name__}). "
                "Start it with `ollama serve` (or open the Ollama app)."
            ) from e
        models = listed.get("models", []) if isinstance(listed, dict) else listed.models
        names = {getattr(m, "model", None) or m.get("model") or m.get("name") for m in models}
        if self.model not in names and f"{self.model}:latest" not in names:
            raise LLMError(
                f"Ollama model '{self.model}' is not pulled. Run `ollama pull {self.model}` "
                f"or set OLLAMA_MODEL in .env. Available: {sorted(n for n in names if n)}"
            )

    def structured(self, system: str, user: str, schema: type[T], retries: int = 2) -> T:
        """Chat with `format=<JSON schema>`, validate with Pydantic, retry on failure."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        last: Exception | None = None
        for attempt in range(retries + 1):
            self.last_attempts = attempt + 1
            resp = self._client.chat(
                model=self.model,
                messages=messages,
                format=schema.model_json_schema(),
                # num_predict caps runaway generations (CPU decoding is ~6 tokens/s).
                options={"temperature": 0, "seed": 42, "num_predict": 200},
                think=False,
                keep_alive="30m",  # avoid reloading the model between calls
            )
            content = resp["message"]["content"] if isinstance(resp, dict) else resp.message.content
            self.last_raw = content
            try:
                return schema.model_validate(json.loads(content))
            except (json.JSONDecodeError, ValidationError) as e:
                last = e
                messages = [
                    *messages,
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": f"That reply was invalid ({e}). Reply again with "
                        "valid JSON matching the schema exactly.",
                    },
                ]
        raise LLMError(f"LLM reply failed validation after {retries + 1} attempts: {last}")

    def stated_cutoff(self) -> str:
        """The model's *self-reported* training cutoff (rule 3), cached per model name."""
        from foresight.config import get_settings

        path = get_settings().foresight_data_dir / "llm_cutoffs.json"
        cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if self.model not in cache:
            try:
                cache[self.model] = self.structured(
                    "Answer briefly.", _CUTOFF_PROMPT, _Cutoff
                ).cutoff
            except Exception:
                return "unknown"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        return cache[self.model]
