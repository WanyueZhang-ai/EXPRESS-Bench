import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


class FakeEngine:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def predict(self, request):
        self.requests.append(request)
        return self.responses.pop(0)


class InternFullCallBackendTests(unittest.TestCase):
    def test_region_selection_scores_all_rooms_without_gold_answer(self):
        from InternDecision_scripts.full_call_backend import InternFullCallBackend

        rooms = [f"room_{i}" for i in range(20)]
        responses = []
        for start, end in ((0, 16), (16, 20)):
            answers = {
                f"region_{i}": {"type": "noul", "noul": {3: 0.95, 12: 0.8, 18: 0.7}.get(i, 0.1)}
                for i in range(start, end)
            }
            responses.append({"answers": answers})
        engine = FakeEngine(responses)
        backend = InternFullCallBackend(engine, answer_backend="qwen3_5", qwen_fn=lambda *args: "answer")

        self.assertEqual(backend.select_regions("Find the desk", rooms), [3, 12, 18])
        self.assertEqual([len(r["questions"]) for r in engine.requests], [16, 4])
        self.assertTrue(all("answer" not in r["state"] for r in engine.requests))
        self.assertTrue(all(not r.get("images") for r in engine.requests))

    def test_stop_uses_current_image_and_binary_probability(self):
        from InternDecision_scripts.full_call_backend import InternFullCallBackend

        engine = FakeEngine([{"answers": {"stop": {"type": "noul", "noul": 0.83}}}])
        backend = InternFullCallBackend(engine, answer_backend="qwen3_5", qwen_fn=lambda *args: "answer")

        self.assertTrue(backend.should_stop("Is there a desk?", "/tmp/current.png"))
        self.assertEqual(engine.requests[0]["images"], ["/tmp/current.png"])
        self.assertNotIn("answer", engine.requests[0]["state"])

    def test_eac_judge_returns_existing_score_format(self):
        from InternDecision_scripts.full_call_backend import InternFullCallBackend

        engine = FakeEngine([{"answers": {
            "grounding": {"type": "choice", "choice": "0.5"},
            "accuracy": {"type": "choice", "choice": "4"},
        }}])
        backend = InternFullCallBackend(engine, answer_backend="qwen3_5", qwen_fn=lambda *args: "answer")

        self.assertEqual(backend.judge("What color?", "white", "cream", "/tmp/final.png"), "0.5,4")
        self.assertEqual(engine.requests[0]["images"], ["/tmp/final.png"])
        self.assertEqual(engine.requests[0]["state"]["reference_answer"], "white")
        self.assertEqual(engine.requests[0]["questions"]["grounding"]["criteria"].keys(), {"0", "0.5", "1"})

    def test_qwen_answer_backend_uses_current_image_and_budget_prompt(self):
        from InternDecision_scripts.full_call_backend import InternFullCallBackend

        calls = []
        def qwen(prompt, text, image):
            calls.append((prompt, text, image))
            return "A: a white desk"
        backend = InternFullCallBackend(FakeEngine([]), answer_backend="qwen3_5", qwen_fn=qwen)

        self.assertEqual(backend.answer("What is near the door?", "/tmp/current.png"), "a white desk")
        self.assertEqual(backend.answer("What is near the door?", None), "a white desk")
        self.assertEqual(calls[0][0], "./prompt/answer.txt")
        self.assertEqual(calls[0][2], "/tmp/current.png")
        self.assertEqual(calls[1][0], "./prompt/random_answer.txt")
        self.assertIsNone(calls[1][2])

    def test_intern_answer_backend_uses_checkpoint_generator_and_never_qwen(self):
        from InternDecision_scripts.full_call_backend import InternFullCallBackend

        calls = []
        def generate(engine, prompt, text, image):
            calls.append((prompt, text, image))
            return "A: a white desk"
        def forbidden_qwen(*args):
            raise AssertionError("Qwen must not be called")
        engine = FakeEngine([])
        backend = InternFullCallBackend(engine, answer_backend="intern_generate",
                                        qwen_fn=forbidden_qwen, intern_generate_fn=generate)

        self.assertEqual(backend.answer("What is near the door?", "/tmp/current.png"), "a white desk")
        self.assertEqual(backend.answer("What is near the door?", None), "a white desk")
        self.assertEqual(calls[0][2], "/tmp/current.png")
        self.assertIsNone(calls[1][2])

    def test_checkpoint_generator_reuses_loaded_intern_weights(self):
        from InternDecision_scripts.full_call_backend import generate_from_intern_checkpoint

        seen = {}
        class FakeInputs(dict):
            def __init__(self):
                super().__init__(input_ids=[[1, 2]])
                self.input_ids = [[1, 2]]
            def to(self, device):
                seen["device"] = str(device)
                return self
        class FakeProcessor:
            def apply_chat_template(self, messages, **kwargs):
                seen["messages"] = messages
                seen["template"] = kwargs
                return FakeInputs()
            def batch_decode(self, ids, **kwargs):
                return ["A: a desk"]
        class FakeModel:
            device = "cpu"
            def generate(self, **kwargs):
                seen["generation"] = kwargs
                return [[1, 2, 3]]
        engine = SimpleNamespace(model=SimpleNamespace(
            backend=SimpleNamespace(model=FakeModel(), processor=FakeProcessor())
        ))
        with tempfile.TemporaryDirectory() as temp:
            prompt = Path(temp) / "prompt.txt"
            prompt.write_text("[system]:\nBe concise.\n[user]:\nAnswer: ")
            image = Path(temp) / "frame.png"
            image.write_bytes(b"image")
            result = generate_from_intern_checkpoint(engine, str(prompt), "Q: Where?\nA: ", str(image))
        self.assertEqual(result, "A: a desk")
        self.assertFalse(seen["template"]["enable_thinking"])
        self.assertEqual(seen["messages"][1]["content"][0]["image"], str(image))
        self.assertEqual(seen["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
