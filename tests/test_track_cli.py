import json
import os
from pathlib import Path

import pytest

from vasts import track_cli
from vasts.synthetic import make_synthetic_video


def arguments(tmp_path):
    return ["--input-video", str(tmp_path / "video.mp4"), "--boxes-json", str(tmp_path / "boxes.json"),
            "--output-dir", str(tmp_path / "output")]


@pytest.mark.parametrize("contents", [None, "bad json", "[]", '{"frames": "wrong"}'])
def test_invalid_boxes_are_reported_before_rendering(tmp_path, monkeypatch, capsys, contents):
    if contents is not None:
        (tmp_path / "boxes.json").write_text(contents, encoding="utf-8")
    monkeypatch.setattr(track_cli, "render_tracked_overlay", lambda *args: pytest.fail("must not render"))
    with pytest.raises(SystemExit) as error:
        track_cli.main(arguments(tmp_path))
    assert error.value.code == 2
    assert "Traceback" not in capsys.readouterr().err
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("distance", ["nan", "inf", "0", "-1"])
def test_invalid_distance_is_cli_error(tmp_path, capsys, distance):
    with pytest.raises(SystemExit) as error:
        track_cli.main(arguments(tmp_path) + ["--max-distance", distance])
    assert error.value.code == 2
    assert "finite and > 0" in capsys.readouterr().err


def test_failed_render_does_not_publish_boxes_result(tmp_path, monkeypatch):
    (tmp_path / "boxes.json").write_text('{"frames": []}', encoding="utf-8-sig")
    def fail(*args):
        raise RuntimeError("writer unavailable")
    monkeypatch.setattr(track_cli, "render_tracked_overlay", fail)
    with pytest.raises(SystemExit):
        track_cli.main(arguments(tmp_path))
    assert not list((tmp_path / "output").iterdir())


def test_successful_render_publishes_result(tmp_path):
    (tmp_path / "boxes.json").write_text('{"frames": []}', encoding="utf-8-sig")
    make_synthetic_video(tmp_path / "video.mp4", frame_count=2, size=(32, 32))
    assert track_cli.main(arguments(tmp_path)) == 0
    payload = json.loads((tmp_path / "output" / "boxes_tracked.json").read_text())
    assert payload["summary"]["frames_processed"] == 0
    assert (tmp_path / "output" / "overlay_tracked.mp4").stat().st_size > 0


def test_renderer_rejects_input_output_collision_before_opening(tmp_path, monkeypatch):
    monkeypatch.setattr(track_cli, "_open_capture", lambda *args: pytest.fail("must not open"))
    with pytest.raises(ValueError, match="overwrite"):
        track_cli.render_tracked_overlay(tmp_path / "video.mp4", [], tmp_path / "video.mp4")


@pytest.mark.parametrize("value", ["1e999", r'"\ud800"'])
def test_unwritable_frame_metadata_fails_before_rendering(tmp_path, monkeypatch, capsys, value):
    (tmp_path / "boxes.json").write_text(
        '{"frames":[{"frame_index":0,"timestamp_seconds":' + value + '}]}', encoding="utf-8"
    )
    monkeypatch.setattr(track_cli, "render_tracked_overlay", lambda *args: pytest.fail("must not render"))
    with pytest.raises(SystemExit) as error:
        track_cli.main(arguments(tmp_path))
    assert error.value.code == 2
    assert "Traceback" not in capsys.readouterr().err
    assert not list((tmp_path / "output").iterdir())


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("failure", ["boxes_tracked.json", "overlay_tracked.mp4"])
def test_failed_publication_keeps_tracking_outputs_together(tmp_path, monkeypatch, existing, failure):
    (tmp_path / "boxes.json").write_text('{"frames":[]}', encoding="utf-8")
    output = tmp_path / "output"
    output.mkdir()
    previous = {"boxes_tracked.json": b"old json", "overlay_tracked.mp4": b"old video"} if existing else {}
    for name, content in previous.items():
        (output / name).write_bytes(content)
    replace = os.replace

    def fail_one(source, dest):
        if Path(dest) == output / failure:
            raise PermissionError("locked destination")
        replace(source, dest)

    make_synthetic_video(tmp_path / "video.mp4", frame_count=2, size=(32, 32))
    monkeypatch.setattr(os, "replace", fail_one)
    with pytest.raises(SystemExit) as error:
        track_cli.main(arguments(tmp_path))
    assert error.value.code == 2
    assert {p.name: p.read_bytes() for p in output.iterdir()} == previous


def test_input_video_cannot_be_the_final_overlay(tmp_path, monkeypatch):
    (tmp_path / "boxes.json").write_text('{"frames":[]}', encoding="utf-8")
    args = arguments(tmp_path)
    args[1] = str(tmp_path / "output" / "overlay_tracked.mp4")
    monkeypatch.setattr(track_cli, "_open_capture", lambda *args: pytest.fail("must not open"))
    with pytest.raises(SystemExit) as error:
        track_cli.main(args)
    assert error.value.code == 2


def test_failed_rollback_reports_and_preserves_previous_json(tmp_path, monkeypatch, capsys):
    (tmp_path / "boxes.json").write_text('{"frames":[]}', encoding="utf-8")
    make_synthetic_video(tmp_path / "video.mp4", frame_count=2, size=(32, 32))
    output = tmp_path / "output"
    output.mkdir()
    (output / "boxes_tracked.json").write_bytes(b"old json")
    video = output / "overlay_tracked.mp4"
    video.write_bytes(b"old video")
    replace = os.replace

    def fail_video_and_restore(source, dest):
        if Path(dest) == video or Path(source).name == "previous.json":
            raise PermissionError("locked destination")
        replace(source, dest)

    monkeypatch.setattr(os, "replace", fail_video_and_restore)
    with pytest.raises(SystemExit) as error:
        track_cli.main(arguments(tmp_path))
    assert error.value.code == 2
    backup, = output.glob(".vasts-track-*/previous.json")
    assert str(backup) in capsys.readouterr().err
    assert backup.read_bytes() == b"old json"
    assert video.read_bytes() == b"old video"


def test_empty_overlay_does_not_publish_tracking_result(tmp_path, monkeypatch):
    (tmp_path / "boxes.json").write_text('{"frames":[]}', encoding="utf-8")
    monkeypatch.setattr(track_cli, "render_tracked_overlay", lambda source, frames, path: path.touch())
    with pytest.raises(SystemExit) as error:
        track_cli.main(arguments(tmp_path))
    assert error.value.code == 2
    assert not list((tmp_path / "output").iterdir())
