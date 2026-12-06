"""Unit tests for planning caption segments at pauses in speech."""

from __future__ import annotations

from video_pipeline.core.artifact import ASRArtifact, AutoshotArtifact
from video_pipeline.task.segment_caption.main import segment_user_content
from video_pipeline.task.segment_caption.segment_plan import (
    PLANNED_SEGMENT_SOURCE,
    build_segments,
    parse_silences,
    plan_artifact_id,
    plan_cuts,
    plan_segments,
)

FPS = 10.0

SILENCEDETECT_LOG = """\
[silencedetect @ 0x5] silence_start: -0.01
[silencedetect @ 0x5] silence_end: 1.5 | silence_duration: 1.51
size=N/A time=00:00:30.00 bitrate=N/A
[silencedetect @ 0x5] silence_start: 17.2
[silencedetect @ 0x5] silence_end: 18.0 | silence_duration: 0.8
[silencedetect @ 0x5] silence_start: 55.5
"""


def _plan(segments: list[list[int]]) -> AutoshotArtifact:
    return AutoshotArtifact(
        artifact_id="plan-1",
        user_id="u",
        related_video_id="vid",
        related_video_minio_url="s3://u/videos/vid.mp4",
        related_video_extension="mp4",
        related_video_fps=FPS,
        metadata={"segments": segments},
    )


def _asr(artifact_id: str, start: int, end: int, text: str) -> ASRArtifact:
    return ASRArtifact(
        artifact_id=artifact_id,
        user_id="u",
        related_autoshot_artifact_id="plan-1",
        related_video_minio_url="s3://u/videos/vid.mp4",
        related_video_extension="mp4",
        related_video_fps=FPS,
        related_video_id="vid",
        metadata={"frame_num": [start, end], "text": text},
    )


def test_parse_silences_clamps_start_and_closes_open_silence() -> None:
    assert parse_silences(SILENCEDETECT_LOG, 60.0) == [(0.0, 1.5), (17.2, 18.0), (55.5, 60.0)]


def test_plan_cuts_without_pauses_is_even() -> None:
    assert plan_cuts(60.0) == [0.0, 20.0, 40.0, 60.0]


def test_plan_cuts_moves_to_nearest_pause_in_reach() -> None:
    # Pause mid 17.6 is in reach of the first target (20); the second target (37.6) has the
    # pause at 41.0 in reach, not the one at 50.5 (outside 31.6..43.6); the third target (61)
    # has none in reach (55..67), so it cuts at the target.
    pauses = [(17.2, 18.0), (40.5, 41.5), (50.0, 51.0)]
    assert plan_cuts(70.0, pauses) == [0.0, 17.6, 41.0, 61.0, 70.0]


def test_plan_cuts_short_and_tail_cases() -> None:
    assert plan_cuts(5.0) == [0.0, 5.0]
    assert plan_cuts(25.0) == [0.0, 25.0]
    # 47 s: cut at 20, then 27 s left > 26 -> cut at 40, the 7 s tail joins the 20 s before.
    assert plan_cuts(47.0) == [0.0, 20.0, 47.0]
    assert plan_cuts(0.0) == [0.0, 0.0]


def test_plan_cuts_skips_a_pause_that_would_leave_a_short_tail() -> None:
    # The pause at 26 s would leave 7 s (< min 8), so the cut falls back to the target.
    assert plan_cuts(33.0, [(25.5, 26.5)]) == [0.0, 20.0, 33.0]


def test_plan_segments_in_frames() -> None:
    assert plan_segments(60.0, FPS) == [[0, 200], [200, 400], [400, 600]]
    assert plan_segments(0.0, FPS) == []


def test_build_segments_pairs_each_segment_with_its_own_asr_chunk() -> None:
    plan = _plan([[0, 100], [100, 200], [200, 300]])
    asr = [
        _asr("a2", 100, 200, " then open the menu "),
        _asr("a1", 0, 100, "first select the cell"),
        _asr("ax", 0, 300, "a chunk for another plan is ignored"),
    ]

    segments = build_segments(plan, asr)

    assert [(s.start_frame, s.end_frame) for s in segments] == [(0, 100), (100, 200), (200, 300)]
    first, second, third = segments
    assert (first.audio_text, first.asr_artifact_ids) == ("first select the cell", ["a1"])
    assert (second.audio_text, second.asr_artifact_ids) == ("then open the menu", ["a2"])
    assert (third.audio_text, third.asr_artifact_ids) == ("", [])
    assert (second.start_sec, second.end_sec, second.end_timestamp) == (10.0, 20.0, "00:00:20.000")
    assert first.metadata == {"source": PLANNED_SEGMENT_SOURCE, "plan_artifact_id": "plan-1"}
    assert [s.segment_index for s in segments] == [0, 1, 2]


def test_ids_are_stable() -> None:
    plan = _plan([[0, 100], [100, 200]])
    assert [s.artifact_id for s in build_segments(plan)] == [
        s.artifact_id for s in build_segments(plan)
    ]
    assert len({s.artifact_id for s in build_segments(plan)}) == 2
    assert plan_artifact_id("vid") == plan_artifact_id("vid") != plan_artifact_id("other")


def test_segment_user_content_labels_frames_and_transcript() -> None:
    content = segment_user_content([("00:00:01.000", "data:a"), ("00:00:02.000", "data:b")], "")

    assert content[0] == {"type": "text", "text": "Frame 1 at 00:00:01.000:"}
    assert content[3] == {"type": "image_url", "image_url": {"url": "data:b"}}
    assert content[-1]["text"] == "No narration for this segment; use the frames only."
    spoken = segment_user_content([("00:00:01.000", "data:a")], " click Insert ")
    assert spoken[-1]["text"] == "Narrator transcript for this segment:\nclick Insert"
