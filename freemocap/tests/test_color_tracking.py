from __future__ import annotations

import pytest
from pydantic import ValidationError

from freemocap.core.tasks.mocap.mocap_task_config import (
    ColorMarkerConfig,
    PosthocMocapPipelineConfig,
)
from freemocap.core.types.channel_kind import ChannelKind
from skellytracker.core.tracker.tracker_presets import COLOR_STAGE_NAME, with_color_tracker


def test_color_marker_aliases_and_defaults():
    marker = ColorMarkerConfig(targetColorRgb=(10, 20, 30), hueTolerance=25)
    assert marker.target_color_rgb == (10, 20, 30)
    assert marker.hue_tolerance == 25
    assert marker.min_circularity == 0.5


def test_rgb_out_of_range_is_rejected():
    with pytest.raises(ValidationError):
        ColorMarkerConfig(targetColorRgb=(300, 0, 0))


def test_duplicate_marker_names_are_rejected():
    with pytest.raises(ValidationError):
        PosthocMocapPipelineConfig(colorMarkers=[
            ColorMarkerConfig(name="same"),
            ColorMarkerConfig(name="same"),
        ])


def test_enabled_color_tracking_needs_an_enabled_marker():
    with pytest.raises(ValidationError):
        PosthocMocapPipelineConfig(colorTrackingEnabled=True, colorMarkers=[
            ColorMarkerConfig(name="off", enabled=False),
        ])


def test_saved_color_settings_compose_into_the_tracker_config():
    config = PosthocMocapPipelineConfig(colorTrackingEnabled=True, colorMarkers=[
        ColorMarkerConfig(name="red", target_color_rgb=(255, 0, 0)),
        ColorMarkerConfig(name="green", target_color_rgb=(0, 255, 0), enabled=False),
    ])
    tracker_config = with_color_tracker(
        config.tracker_config,
        [marker.model_dump() for marker in config.color_markers],
        use_morphological_ops=config.color_tracking_use_morphological_ops,
    )
    stage = next(stage for stage in tracker_config.stages if stage.name == COLOR_STAGE_NAME)
    detector = stage.keypoint_detectors[0]
    assert detector.detector_type == "color"
    assert [marker.name for marker in detector.markers] == ["red", "green"]


def test_color_markers_channel_kind_exists():
    assert ChannelKind.COLOR_MARKERS_3D == "COLOR_MARKERS_3D"
