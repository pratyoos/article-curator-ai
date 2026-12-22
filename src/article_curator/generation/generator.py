"""Text generation module supporting causal language models and offline mocks."""

from abc import ABC, abstractmethod
from typing import List, Optional
from article_curator.config.settings import settings
from article_curator.generation.prompt_templates import (
    build_chat_messages,
    build_completion_prompt,
)
from article_curator.retrieval.retriever import RetrievedChunk
from article_curator.utils.device import get_optimal_device, get_optimal_torch_dtype
from article_curator.utils.logger import get_logger

logger = get_logger("generation.generator")


class GenerationError(Exception):
    """Raised when answer generation fails."""


class BaseGenerator(ABC):
    """Abstract interface for RAG answer generators."""

    @abstractmethod
    def generate_answer(self, question: str, chunks: List[RetrievedChunk]) -> str:
        """Synthesize an answer for the given question and retrieved context chunks."""


class HuggingFaceGenerator(BaseGenerator):
    """Answer generator utilizing Hugging Face causal language models."""

    def __init__(
        self,
        model_id: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        self.model_id = model_id or settings.generation.model_id
        self.device = get_optimal_device(device or settings.generation.device)
        self.dtype = get_optimal_torch_dtype(self.device)

        logger.info(
            "Initializing HuggingFaceGenerator (model=%s, device=%s, dtype=%s)",
            self.model_id,
            self.device,
            self.dtype,
        )

        import importlib.util
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        has_accelerate = importlib.util.find_spec("accelerate") is not None
        base_kwargs = {}
        if self.dtype is not None:
            base_kwargs["dtype"] = self.dtype

        if has_accelerate:
            base_kwargs["device_map"] = {"": self.device}

        try:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **base_kwargs)
        except TypeError:
            fallback_kwargs = dict(base_kwargs)
            fallback_kwargs.pop("dtype", None)
            if self.dtype is not None:
                fallback_kwargs["torch_dtype"] = self.dtype
            self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **fallback_kwargs)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        if not has_accelerate:
            self.model.to(self.device)

        self.model.eval()
        logger.info("Loaded LLM model %s onto device %s", self.model_id, self.device)

    def generate_answer(self, question: str, chunks: List[RetrievedChunk]) -> str:
        """Generate answer using Hugging Face model and chat templates.

        Args:
            question: User question.
            chunks: List of retrieved context chunks.

        Returns:
            Generated answer string.
        """
        import torch

        if not chunks:
            return "No relevant sources were found to answer your question."

        messages = build_chat_messages(question, chunks)

        try:
            if hasattr(self.tokenizer, "apply_chat_template"):
                prompt_text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                prompt_text = build_completion_prompt(question, chunks)

            inputs = self.tokenizer(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=settings.generation.max_context_tokens,
            ).to(self.device)

            eos_token_id = self.tokenizer.eos_token_id or 2
            generation_kwargs = {
                "max_new_tokens": settings.generation.max_new_tokens,
                "do_sample": settings.generation.do_sample,
                "pad_token_id": eos_token_id,
                "repetition_penalty": settings.generation.repetition_penalty,
            }
            if settings.generation.do_sample:
                generation_kwargs["temperature"] = settings.generation.temperature

            with torch.inference_mode():
                output = self.model.generate(**inputs, **generation_kwargs)

            generated_tokens = output[0][inputs["input_ids"].shape[1] :]
            answer = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
            return answer

        except Exception as exc:
            logger.error("Generation failed for question %r: %s", question[:50], exc)
            raise GenerationError(f"Failed to generate answer: {exc}") from exc


class MockGenerator(BaseGenerator):
    """Offline mock generator producing concise synthesis for testing."""

    def __init__(self, prefix: str = "Mock synthesis: ") -> None:
        self.prefix = prefix

    def generate_answer(self, question: str, chunks: List[RetrievedChunk]) -> str:
        if not chunks:
            return "No relevant sources found."

        titles = [c.title for c in chunks if c.title != "Untitled"]
        title_str = ", ".join(titles[:3]) if titles else "provided sources"
        summary_preview = chunks[0].preview(120)
        return f"{self.prefix}Based on {title_str}, answering '{question}': {summary_preview}"


def get_generator(
    use_mock: bool = False,
    model_id: Optional[str] = None,
    device: Optional[str] = None,
) -> BaseGenerator:
    """Factory helper to obtain an answer generator.

    Args:
        use_mock: If True, returns an offline MockGenerator.
        model_id: Optional Hugging Face model repository or local path.
        device: Optional target compute device.

    Returns:
        Instance conforming to BaseGenerator.
    """
    if use_mock:
        return MockGenerator()
    try:
        return HuggingFaceGenerator(model_id=model_id, device=device)
    except Exception as exc:
        logger.warning(
            "Failed to load HuggingFaceGenerator (%s). Falling back to MockGenerator.",
            exc,
        )
        return MockGenerator()

