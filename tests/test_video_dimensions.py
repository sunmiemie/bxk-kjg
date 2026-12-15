import json
import cv2
import numpy as np
import pytest

from vasts import pipeline, track_cli


class Capture:
    def __init__(self, size):
        width, height = size
        self.frame = np.full((height, width, 3), 128, dtype=np.uint8)
        self.read_count = 0
        self.released = False

    def get(self, prop):
        return 1 if prop == cv2.CAP_PROP_FRAME_COUNT else 10

    def read(self):
        self.read_count += 1
        return (True, self.frame.copy()) if self.read_count == 1 else (False, None)

    def release(self):
        self.released = True


@pytest.mark.parametrize("size", [(35, 32), (34, 33), (35, 33)])
def test_odd_writer_dimensions_fail_before_opening_encoder(tmp_path, monkeypatch, size):
    output = tmp_path / "overlay.mp4"
    output.write_bytes(b"existing overlay")
    monkeypatch.setattr(cv2, "VideoWriter", lambda *args: pytest.fail("must not open encoder"))

    with pytest.raises(ValueError, match="even.*cropping"):
        pipeline._create_writer(output, 10.0, size)

    assert output.read_bytes() == b"existing overlay"


@pytest.mark.parametrize("size", [(35, 32), (34, 33), (35, 33)])
@pytest.mark.parametrize("existing", [False, True])
def test_detector_rejects_odd_video_without_publishing_artifacts(tmp_path, monkeypatch, size, existing):
    capture = Capture(size)
    monkeypatch.setattr(pipeline, "_open_capture", lambda _: capture)
    previous = {name: ("previous " + name).encode() for name in ("overlay.mp4", "saliency.mp4", "boxes.json")}
    if existing:
        for name, data in previous.items():
            (tmp_path / name).write_bytes(data)

    with pytest.raises(ValueError, match="even.*cropping"):
        pipeline.run_pipeline(input_path="input.avi", output_dir=tmp_path, save_video=True, save_maps=True)

    assert capture.released
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == (previous if existing else {})


@pytest.mark.parametrize("size", [(35, 32), (34, 33), (35, 33)])
@pytest.mark.parametrize("existing", [False, True])
def test_tracked_odd_video_preserves_destination_and_cleans_temporary(tmp_path, monkeypatch, size, existing):
    capture = Capture(size)
    monkeypatch.setattr(track_cli, "_open_capture", lambda _: capture)
    output = tmp_path / "overlay_tracked.mp4"
    previous = b"previous tracked overlay"
    if existing:
        output.write_bytes(previous)

    with pytest.raises(ValueError, match="even.*cropping"):
        track_cli.render_tracked_overlay("input.avi", [{"frame_index": 0, "boxes": []}], output)

    assert capture.released
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == ({output.name: previous} if existing else {})


@pytest.mark.parametrize("size", [(35, 32), (34, 33), (35, 33)])
def test_odd_input_still_supports_json_and_maps_without_video(tmp_path, monkeypatch, size):
    capture = Capture(size)
    monkeypatch.setattr(pipeline, "_open_capture", lambda _: capture)
    result = pipeline.run_pipeline(input_path="input.avi", output_dir=tmp_path, save_maps=True)
    payload = json.loads(result.boxes_path.read_text())

    assert capture.released
    assert result.frames_processed == 1
    assert (payload["source"]["width"], payload["source"]["height"]) == size
    maps = list((tmp_path / "maps").glob("*.png"))
    assert len(maps) == 6
    for path in maps:
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        assert image.shape == (size[1], size[0])
    assert not list(tmp_path.glob("*.mp4"))


def test_even_video_writer_keeps_requested_dimensions_and_frames(tmp_path):
    output = tmp_path / "even.mp4"
    writer = pipeline._create_writer(output, 10.0, (34, 32))
    try:
        for value in (50, 150):
            writer.write(np.full((32, 34, 3), value, dtype=np.uint8))
    finally:
        writer.release()
    capture = cv2.VideoCapture(str(output))
    shapes = []
    try:
        assert capture.isOpened()
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            shapes.append(frame.shape)
    finally:
        capture.release()
    assert shapes == [(32, 34, 3), (32, 34, 3)]
