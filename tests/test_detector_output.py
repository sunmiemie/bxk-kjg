from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from vasts import cli, pipeline
from vasts.synthetic import make_synthetic_video


@pytest.mark.parametrize("existing", [False, True])
def test_map_failure_does_not_publish_partial_detector_videos(tmp_path, capsys, existing):
    source = make_synthetic_video(tmp_path / "input.mp4", frame_count=3, size=(64, 48))
    out = tmp_path / "results"
    out.mkdir()
    args = ["--input", str(source), "--output-dir", str(out), "--save-video"]
    if existing:
        assert cli.main(args) == 0
    (out / "maps").write_bytes(b"blocks creation of the maps directory")
    before = {p.name: p.read_bytes() for p in out.iterdir()}

    with pytest.raises(SystemExit) as exc:
        cli.main([*args, "--save-maps"])

    assert exc.value.code == 2
    assert "maps" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


@pytest.mark.parametrize("failure", ["open", "write", "overlay", "saliency", "capture", "empty"])
def test_detector_failure_closes_all_resources_and_preserves_outputs(tmp_path, monkeypatch, failure):
    previous = {name: name.encode() for name in ("overlay.mp4", "saliency.mp4", "boxes.json")}
    for name, content in previous.items():
        (tmp_path / name).write_bytes(content)
    capture = Mock()
    capture.get.return_value = 10
    capture.read.side_effect = [(True, np.zeros((32, 32, 3), dtype=np.uint8)), (False, None)]
    overlay, saliency = Mock(), Mock()
    for name, resource in (("overlay", overlay), ("saliency", saliency), ("capture", capture)):
        if failure == name:
            resource.release.side_effect = cv2.error("simulated release failure")
    if failure == "write":
        saliency.write.side_effect = cv2.error("simulated write failure")

    def create_writer(path, *_):
        if path.name == "overlay.mp4":
            path.write_bytes(b"new overlay")
            return overlay
        path.write_bytes(b"" if failure == "empty" else b"new saliency")
        if failure == "open":
            raise cv2.error("simulated encoder open failure")
        return saliency

    monkeypatch.setattr(pipeline, "_open_capture", lambda _: capture)
    monkeypatch.setattr(pipeline, "_create_writer", create_writer)
    with pytest.raises((cv2.error, OSError), match="simulated|empty"):
        pipeline.run_pipeline(input_path="input.mp4", output_dir=tmp_path, save_video=True)

    capture.release.assert_called_once()
    overlay.release.assert_called_once()
    assert saliency.release.call_count == (0 if failure == "open" else 1)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == previous


def test_detector_checks_both_destinations_before_replacing_overlay(tmp_path):
    source = make_synthetic_video(tmp_path / "input.mp4", frame_count=1, size=(64, 48))
    overlay = tmp_path / "overlay.mp4"
    overlay.write_bytes(b"previous overlay")
    (tmp_path / "saliency.mp4").mkdir()
    before = set(tmp_path.iterdir())

    with pytest.raises(IsADirectoryError, match="saliency.mp4"):
        pipeline.run_pipeline(input_path=source, output_dir=tmp_path, save_video=True)

    assert set(tmp_path.iterdir()) == before
    assert overlay.read_bytes() == b"previous overlay"


def test_detector_replaces_both_videos_after_encoding(tmp_path):
    source = make_synthetic_video(tmp_path / "input.mp4", frame_count=3, size=(64, 48))
    out = tmp_path / "results"
    out.mkdir()
    videos = [out / "overlay.mp4", out / "saliency.mp4"]
    for video in videos:
        video.write_bytes(b"previous video")

    pipeline.run_pipeline(input_path=source, output_dir=out, save_video=True)

    assert set(out.iterdir()) == {*videos, out / "boxes.json"}
    for video in videos:
        capture = cv2.VideoCapture(str(video))
        try:
            for _ in range(3):
                ok, frame = capture.read()
                assert ok and frame.shape[:2] == (48, 64)
            assert not capture.read()[0]
        finally:
            capture.release()
