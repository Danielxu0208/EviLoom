from types import SimpleNamespace

from PIL import Image

from eviloom.memory.ocr_repair import (clean_and_reorder, clean_ocr_text, collapse_repetition, degenerate, max_run,
                                       repair_repetition)


def test_degeneracy_and_collapse():
    assert not degenerate("Receipt £5.80\nItem £5.80")
    assert degenerate("National National National National")
    assert max_run("A A A A") == 4 and max_run("") == 0
    collapsed = collapse_repetition("Rail Rail Rail Rail Station")
    assert not degenerate(collapsed) and "Station" in collapsed


def test_disclaimers_are_emptied_and_real_text_kept():
    for disclaimer in ["(No text is visible in the image.)", "There is no visible text in the image.",
                       "(No text visible in any of the provided video frames.)",
                       "The image contains no visible text, either printed or handwritten.", "NONE"]:
        assert clean_ocr_text(disclaimer) == "", disclaimer
    real = " Peterhouse May Ball 2024\n£165.00 "
    assert clean_ocr_text(real) == real


def test_clean_and_reorder_follows_the_reference():
    records = [{"image_path": "x/b.jpg", "ocr_text": "(No text is visible in the image.)"},
               {"image_path": "x/a.jpg", "ocr_text": "Gate B12"}]
    ordered, emptied = clean_and_reorder(records, "image_path", [{"image_path": "y/a.jpg"}, {"image_path": "y/b.jpg"}])
    assert emptied == 1 and [r["ocr_text"] for r in ordered] == ["Gate B12", ""]


class Sampler:
    """Degenerate at the first temperature, clean at the second."""

    def __init__(self):
        self.temperatures = []

    def create(self, **kwargs):
        self.temperatures.append(kwargs["temperature"])
        text = "Gate Gate Gate Gate" if kwargs["temperature"] < 0.9 else "Gate B12"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def test_repair_escalates_temperature_and_falls_back(tmp_path):
    Image.new("RGB", (8, 8)).save(tmp_path / "a.jpg")
    records = [{"image_path": "x/a.jpg", "ocr_text": "Gate Gate Gate Gate"},
               {"image_path": "x/missing.jpg", "ocr_text": "Exit Exit Exit Exit Now"},
               {"image_path": "x/ok.jpg", "ocr_text": "Platform 2"}]
    sampler = Sampler()
    repaired, stats = repair_repetition(records, "image", SimpleNamespace(chat=SimpleNamespace(completions=sampler)),
                                        "vlm", image_dir=tmp_path, video_dir=tmp_path, frame_dir=tmp_path / "f",
                                        workers=1)
    assert sampler.temperatures == [0.6, 0.6, 0.9]
    assert [(r["ocr_text"], r.get("ocr_fixed")) for r in repaired] == [
        ("Gate B12", "fixed@t0.9"), ("Exit Exit Now", "no-media"), ("Platform 2", None)]
    assert stats == {"fixed": 1, "sanitized-fallback": 0, "no-media": 1}
