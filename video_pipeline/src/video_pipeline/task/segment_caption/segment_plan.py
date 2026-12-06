"""Caption segments for the data flow: even chunks that end at pauses in speech.

``plan_segments`` cuts a video into segments of about ``target_sec``. Each cut moves to the
middle of the nearest pause (from ffmpeg ``silencedetect``) within ``window_sec`` of its
target, so a segment does not end mid-sentence; with no pause in reach it cuts at the target.
Silent videos get plain even chunks. The data flow hands these ranges to preprocessing, so
each segment gets exactly one audio chunk (and so one ASR artifact) and its own frames.
``build_segments`` then pairs each segment with its ASR text.

The plan travels in an ``AutoshotArtifact`` (``metadata["segments"]``), the type that
preprocessing, ASR and the lineage already use, but no shot detection runs. Segments are
``AudioSegmentArtifact`` objects (the type the segment caption task and the data export
already read) tagged ``metadata["source"] == "plan"``. Ids are derived from the video and
plan ids, so a re-run of the same video gives the same ids and cache keys.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from uuid import NAMESPACE_URL, uuid5

from video_pipeline.core.artifact import ASRArtifact, AudioSegmentArtifact, AutoshotArtifact
from video_pipeline.task.video_utils import frames_to_timestamp

PLANNED_SEGMENT_SOURCE = "plan"

_SILENCE_START = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SILENCE_END = re.compile(r"silence_end:\s*([\d.]+)")


def plan_artifact_id(video_id: str) -> str:
    """Deterministic id of a video's segment plan."""
    return str(uuid5(NAMESPACE_URL, f"{video_id}/segment-plan"))


def segment_id(plan_id: str, index: int) -> str:
    """Deterministic id of the ``index``-th segment of a plan."""
    return str(uuid5(NAMESPACE_URL, f"{plan_id}/segment/{index}"))


def parse_silences(ffmpeg_log: str, duration_sec: float) -> list[tuple[float, float]]:
    """Pauses (start, end) in seconds from ffmpeg ``silencedetect`` output.

    A silence still open at the end of the file ends at ``duration_sec``.
    """
    pauses: list[tuple[float, float]] = []
    start: float | None = None
    for line in ffmpeg_log.splitlines():
        if m := _SILENCE_START.search(line):
            start = max(0.0, float(m.group(1)))
        elif (m := _SILENCE_END.search(line)) and start is not None:
            pauses.append((start, float(m.group(1))))
            start = None
    if start is not None and start < duration_sec:
        pauses.append((start, duration_sec))
    return pauses


def plan_cuts(
    duration_sec: float,
    pauses: Sequence[tuple[float, float]] = (),
    target_sec: float = 20.0,
    window_sec: float = 6.0,
    min_sec: float = 8.0,
    max_sec: float = 30.0,
) -> list[float]:
    """Cut points in seconds, 0 and ``duration_sec`` included.

    Every segment is ``min_sec``..``max_sec`` long, except a video shorter than ``min_sec``
    (one segment) and a last piece too short to stand alone and too long to merge, which is
    split evenly with the one before it.
    """
    if duration_sec <= 0:
        return [0.0, 0.0]
    mids = sorted((a + b) / 2 for a, b in pauses)
    cuts = [0.0]
    while duration_sec - cuts[-1] > target_sec + window_sec:
        start = cuts[-1]
        target = start + target_sec
        low = max(start + min_sec, target - window_sec)
        high = min(start + max_sec, target + window_sec)
        in_reach = [m for m in mids if low <= m <= high and duration_sec - m >= min_sec]
        cuts.append(min(in_reach, key=lambda m: abs(m - target)) if in_reach else target)
    cuts.append(duration_sec)
    if len(cuts) > 2 and cuts[-1] - cuts[-2] < min_sec:
        del cuts[-2]  # the last piece joins the one before it
        if cuts[-1] - cuts[-2] > max_sec:
            cuts.insert(-1, (cuts[-2] + cuts[-1]) / 2)
    return cuts


def plan_segments(
    duration_sec: float,
    fps: float,
    pauses: Sequence[tuple[float, float]] = (),
    **limits: float,
) -> list[list[int]]:
    """Segment frame ranges ``[start, end]`` for a video (see ``plan_cuts`` for ``limits``)."""
    frames = [round(t * fps) for t in plan_cuts(duration_sec, pauses, **limits)]
    return [[a, b] for a, b in zip(frames[:-1], frames[1:], strict=True) if b > a]


def build_segments(
    plan: AutoshotArtifact, asr_artifacts: Sequence[ASRArtifact] = ()
) -> list[AudioSegmentArtifact]:
    """One caption segment per range in ``plan.metadata["segments"]``, with the text of the
    ASR chunk cut for exactly that range (empty for silent videos)."""
    fps = plan.related_video_fps
    asr_by_range: dict[tuple[int, int], ASRArtifact] = {}
    for asr in asr_artifacts:
        frames = (asr.metadata or {}).get("frame_num") or []
        if len(frames) == 2:
            asr_by_range[(int(frames[0]), int(frames[1]))] = asr

    ranges = (plan.metadata or {}).get("segments", [])
    segments: list[AudioSegmentArtifact] = []
    for index, (start_frame, end_frame) in enumerate(ranges):
        asr = asr_by_range.get((int(start_frame), int(end_frame)))
        segments.append(
            AudioSegmentArtifact(
                artifact_id=segment_id(plan.artifact_id, index),
                user_id=plan.user_id,
                metadata={"source": PLANNED_SEGMENT_SOURCE, "plan_artifact_id": plan.artifact_id},
                asr_artifact_ids=[asr.artifact_id] if asr else [],
                related_video_id=plan.related_video_id,
                related_video_minio_url=plan.related_video_minio_url,
                related_video_extension=plan.related_video_extension,
                related_video_fps=fps,
                segment_index=index,
                start_frame=start_frame,
                end_frame=end_frame,
                start_sec=round(start_frame / fps, 3),
                end_sec=round(end_frame / fps, 3),
                start_timestamp=frames_to_timestamp(start_frame, fps),
                end_timestamp=frames_to_timestamp(end_frame, fps),
                audio_text=str((asr.metadata or {}).get("text", "")).strip() if asr else "",
            )
        )
    return segments
