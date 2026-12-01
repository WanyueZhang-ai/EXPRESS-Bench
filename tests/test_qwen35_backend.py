from gpt import qwen3_5


def test_qwen35_call_uses_non_thinking_template_and_keeps_image(tmp_path, monkeypatch):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("system\nYou are concise.\nuser\nQ: ")
    image = tmp_path / "frame.png"
    image.write_bytes(b"image placeholder")
    seen = {}

    class FakeInputs:
        input_ids = [[11, 12]]

        def to(self, device):
            seen["device"] = device
            return self

        def keys(self):
            return ["input_ids"]

        def __getitem__(self, key):
            return self.input_ids

    class FakeModel:
        device = "cuda:0"

        def generate(self, **kwargs):
            seen["generate"] = kwargs
            return [[11, 12, 13]]

    class FakeProcessor:
        def apply_chat_template(self, messages, **kwargs):
            seen["messages"] = messages
            seen["template"] = kwargs
            return FakeInputs()

        def batch_decode(self, ids, **kwargs):
            return ["yes"]

    monkeypatch.setattr("gpt._load_qwen3_5", lambda device=None: (FakeModel(), FakeProcessor()))
    assert qwen3_5(str(prompt), "is there a chair?", str(image), device="cuda:0") == "yes"
    assert seen["template"]["enable_thinking"] is False
    assert seen["messages"][1]["content"][0]["image"] == str(image)


def test_region_response_accepts_qwen35_label_and_spaces():
    from main import parse_relevant_regions
    regions = ["bathroom", "bedroom", "dining room", "kitchen", "unknown"]
    assert parse_relevant_regions("REGION: kitchen, dining room", regions) == [3, 2]
