"""Intern-Decision backends for every non-Prismatic Fine-EQA model call."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Sequence

from gpt import prompt_make


def generate_from_intern_checkpoint(
    engine: Any,
    prompt_path: str,
    prompt_text: str,
    image_path: str | None,
) -> str:
    """Use the already loaded Intern checkpoint for open-ended QA."""
    import torch

    backend = engine.model.backend
    model = backend.model
    processor = backend.processor
    system, user = prompt_make(prompt_path, prompt_text)
    content = []
    if image_path is not None:
        image = Path(image_path).expanduser()
        if not image.is_file():
            raise FileNotFoundError(f"Intern answer image does not exist: {image}")
        content.append({"type": "image", "image": str(image)})
    content.append({"type": "text", "text": user})
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": content},
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        output_ids = model.generate(**inputs, do_sample=False, max_new_tokens=512)
    completion_ids = [
        output[len(prefix):] for prefix, output in zip(inputs.input_ids, output_ids)
    ]
    return processor.batch_decode(
        completion_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()


class InternFullCallBackend:
    """Route region, stop, answer, and EAC calls through explicit backends."""

    def __init__(
        self,
        engine: Any,
        *,
        answer_backend: str,
        qwen_fn: Callable[[str, str, str | None], str] | None = None,
        intern_generate_fn: Callable[[Any, str, str, str | None], str] = generate_from_intern_checkpoint,
        region_threshold: float = 0.5,
        stop_threshold: float = 0.5,
        max_regions: int = 3,
    ) -> None:
        if answer_backend not in {"qwen3_5", "intern_generate"}:
            raise ValueError(f"Unknown final-answer backend: {answer_backend}")
        if not 0 <= region_threshold <= 1 or not 0 <= stop_threshold <= 1:
            raise ValueError("Decision thresholds must lie in [0, 1]")
        if max_regions < 1:
            raise ValueError("max_regions must be positive")
        self.engine = engine
        self.answer_backend = answer_backend
        self.qwen_fn = qwen_fn
        self.intern_generate_fn = intern_generate_fn
        self.region_threshold = region_threshold
        self.stop_threshold = stop_threshold
        self.max_regions = max_regions

    @staticmethod
    def _probability(response: dict, name: str) -> float:
        answer = response.get("answers", {}).get(name, {})
        value = float(answer["noul"])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid Intern probability for {name}: {value}")
        return value

    def select_regions(self, question: str, regions: Sequence[str]) -> list[int]:
        scores = []
        eligible = [(i, name) for i, name in enumerate(regions) if name != "unknown"]
        for start in range(0, len(eligible), 16):
            batch = eligible[start:start + 16]
            questions = {
                f"region_{i}": {
                    "type": "noul",
                    "instructions": (
                        f"Could exploring the {name} help answer the question? "
                        "Choose yes only if this room is relevant."
                    ),
                }
                for i, name in batch
            }
            response = self.engine.predict({
                "state": {"question": question},
                "questions": questions,
            })
            scores.extend((i, self._probability(response, f"region_{i}")) for i, _ in batch)
        selected = [
            i for i, probability in sorted(scores, key=lambda item: (-item[1], item[0]))
            if probability >= self.region_threshold
        ]
        return selected[:self.max_regions]

    def should_stop(self, question: str, image_path: str) -> bool:
        response = self.engine.predict({
            "state": {"question": question},
            "questions": {
                "stop": {
                    "type": "noul",
                    "instructions": (
                        "Does the current image contain enough visual evidence "
                        "to answer the question? Answer yes only if it does."
                    ),
                }
            },
            "images": [image_path],
        })
        return self._probability(response, "stop") >= self.stop_threshold

    def answer(self, question: str, image_path: str | None) -> str:
        prompt = "./prompt/answer.txt" if image_path is not None else "./prompt/random_answer.txt"
        text = f"Q: {question}\nA: " if image_path is not None else question
        if self.answer_backend == "qwen3_5":
            if self.qwen_fn is None:
                raise RuntimeError("Qwen answer backend is not configured")
            response = self.qwen_fn(prompt, text, image_path)
        else:
            response = self.intern_generate_fn(self.engine, prompt, text, image_path)
        if not isinstance(response, str):
            raise TypeError("Final-answer model must return text")
        answer = response.removeprefix("A:").strip()
        if not answer:
            raise ValueError("Final-answer model returned an empty answer")
        return answer

    def judge(self, question: str, reference_answer: str, response: str, image_path: str) -> str:
        result = self.engine.predict({
            "state": {
                "question": question,
                "reference_answer": reference_answer,
                "response": response,
            },
            "questions": {
                "grounding": {
                    "type": "choice",
                    "instructions": (
                        "How well is the response grounded in the current image? "
                        "0 means unsupported, 0.5 means partly supported, 1 means supported."
                    ),
                    "criteria": {"0": "unsupported", "0.5": "partly supported", "1": "supported"},
                },
                "accuracy": {
                    "type": "choice",
                    "instructions": (
                        "How accurate is the response given the question, reference answer, "
                        "and image? 1 is wrong and 5 is fully correct."
                    ),
                    "criteria": {str(i): f"accuracy {i} of 5" for i in range(1, 6)},
                },
            },
            "images": [image_path],
        })
        answers = result.get("answers", {})
        grounding = answers.get("grounding", {}).get("choice")
        accuracy = answers.get("accuracy", {}).get("choice")
        if grounding not in {"0", "0.5", "1"} or accuracy not in {"1", "2", "3", "4", "5"}:
            raise ValueError(f"Invalid Intern EAC response: {result}")
        return f"{grounding},{accuracy}"
