"""The vision-language model wrapper.

Loading is lazy and thread-safe: the API can serve ``/health`` and the UI long before any
model is resident, and two concurrent callers cannot start two loads.

Generation streams, for two reasons: progress is visible while a long answer is produced,
and the caller can report token counts. Streaming costs about 3% throughput, which is
worth paying for a UI that is never silent.

The assistant turn is **prefilled**. Left to itself the model happily answers a request for
an action list with an empty array and a polite summary; seeding the reply with the opening
of the first object forces it to continue writing real content. This single change is what
made the action pass reliable.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

import torch
from transformers import AutoProcessor, TextIteratorStreamer

from ..core.errors import ModelUnavailableError, ReasoningError
from ..core.settings import Settings, get_settings

Reporter = Callable[..., None]


def _bitsandbytes_available() -> bool:
    try:
        import bitsandbytes  # noqa: F401

        return True
    except Exception:
        return False


class VisionLanguagePlanner:
    """Lazy-loaded multimodal generator."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.config = self.settings.reasoning
        self.model: Any = None
        self.processor: Any = None
        self.quantization = "none"
        self.load_seconds: float | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ load

    @property
    def loaded(self) -> bool:
        return self.model is not None

    @property
    def device(self) -> str:
        if self.config.device == "cpu":
            return "cpu"
        if self.config.device == "cuda":
            return "cuda"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _resolve_quantization(self) -> str:
        setting = str(self.config.quantization).lower()
        if self.device != "cuda" or setting == "none":
            return "none"
        if setting in ("4bit", "8bit"):
            return setting if _bitsandbytes_available() else "none"
        # auto: quantise when the card cannot hold bf16 weights plus the perception models
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        if total_gb < self.config.quantize_below_vram_gb and _bitsandbytes_available():
            return "4bit"
        return "none"

    def load(self, progress: Reporter | None = None) -> None:
        report = progress or (lambda *a, **k: None)
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            started = time.time()
            self.quantization = self._resolve_quantization()
            kwargs: dict[str, Any] = {"token": self.settings.hf_token}

            if self.device == "cuda" and self.quantization in ("4bit", "8bit"):
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=self.quantization == "4bit",
                    load_in_8bit=self.quantization == "8bit",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                kwargs["device_map"] = {"": 0}
            elif self.device == "cuda":
                kwargs["dtype"] = torch.bfloat16
                kwargs["device_map"] = "auto"
            else:
                kwargs["dtype"] = torch.float32
                kwargs["device_map"] = "cpu"

            suffix = f" ({self.quantization})" if self.quantization != "none" else ""
            report(f"Loading {self.config.model_id} on {self.device}{suffix}")
            try:
                model_cls = self._model_class()
                self.model = model_cls.from_pretrained(self.config.model_id, **kwargs).eval()
                self.processor = AutoProcessor.from_pretrained(
                    self.config.model_id, token=self.settings.hf_token
                )
            except Exception as exc:
                raise ModelUnavailableError(
                    f"reasoning model could not be loaded: {exc}",
                    details={"model": self.config.model_id, "device": self.device},
                ) from exc
            self.load_seconds = round(time.time() - started, 1)
            report(f"Reasoning model ready in {self.load_seconds}s")

    def _model_class(self) -> Any:
        """Resolve the right multimodal class for the configured checkpoint."""
        import transformers

        for name in ("Qwen3VLForConditionalGeneration", "AutoModelForImageTextToText"):
            candidate = getattr(transformers, name, None)
            if candidate is not None and (name != "Qwen3VLForConditionalGeneration" or "qwen3" in self.config.model_id.lower()):
                return candidate
        return transformers.AutoModelForVision2Seq

    def unload(self) -> None:
        self.model = self.processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def info(self) -> dict[str, Any]:
        return {
            "model": self.config.model_id,
            "device": self.device,
            # report what *would* be used before loading, rather than a misleading "none"
            "quantization": self.quantization if self.loaded else self._resolve_quantization(),
            "loaded": self.loaded,
            "load_seconds": self.load_seconds,
        }

    # ------------------------------------------------------------ generation

    def generate(
        self,
        image_path: str,
        prompt: str,
        max_new_tokens: int,
        progress: Reporter | None = None,
        label: str = "generation",
        prefill: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Stream one reply. `prefill` seeds the assistant turn."""
        report = progress or (lambda *a, **k: None)
        self.load(report)

        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(image_path)},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        template_kwargs: dict[str, Any] = {
            "tokenize": True,
            "return_dict": True,
            "return_tensors": "pt",
            "add_generation_prompt": True,
        }
        if prefill:
            messages.append({"role": "assistant", "content": [{"type": "text", "text": prefill}]})
            template_kwargs.update(add_generation_prompt=False, continue_final_message=True)

        try:
            inputs = self.processor.apply_chat_template(messages, **template_kwargs)
        except TypeError:
            # older template helpers do not support continuing an assistant turn
            inputs = self.processor.apply_chat_template(
                messages[:1],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            prefill = None
        inputs = inputs.to(self.model.device)

        prompt_tokens = int(inputs["input_ids"].shape[1])
        report(f"{label}: {prompt_tokens} prompt tokens, generating up to {max_new_tokens}")

        streamer = TextIteratorStreamer(
            self.processor.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        failure: dict[str, BaseException] = {}

        def _run() -> None:
            try:
                with torch.inference_mode():
                    self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        streamer=streamer,
                    )
            except BaseException as exc:  # surfaced after the stream ends
                failure["error"] = exc
                streamer.end()

        worker = threading.Thread(target=_run, daemon=True)
        worker.start()

        chunks: list[str] = []
        started = time.time()
        last_report = started
        for chunk in streamer:
            chunks.append(chunk)
            now = time.time()
            if now - last_report > 1.5:
                characters = sum(len(c) for c in chunks)
                report(f"{label}: {characters} chars in {now - started:.0f}s")
                last_report = now
        worker.join(timeout=5)

        if "error" in failure:
            raise ReasoningError(f"{label} failed: {failure['error']}") from failure["error"]

        text = ("" .join(chunks))
        if prefill:
            text = prefill + text
        elapsed = time.time() - started
        report(f"{label}: {len(text)} chars in {elapsed:.1f}s")
        return text, {
            "prompt_tokens": prompt_tokens,
            "seconds": round(elapsed, 1),
            "characters": len(text),
        }
