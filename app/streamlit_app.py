"""Local Streamlit UI for recorded-call and webcam-assisted risk review."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any


def main() -> None:
    """Render the local-only detector interface."""
    try:
        import streamlit as st
    except ImportError as exc:
        raise RuntimeError("Streamlit is required to run the application.") from exc

    st.set_page_config(page_title="Digital Arrest Scam Detector", layout="wide")
    st.title("Multimodal Digital Arrest Scam Detector")
    st.caption("Local-only prototype. Use only consented or synthetic recordings; no network calls are made for inference.")

    with st.sidebar:
        st.header("Input and ablation")
        input_mode = st.radio("Input", ["Recorded call", "Webcam snapshot"], index=0)
        enabled = {
            name: st.checkbox(name.title(), value=True, key=f"enable_{name}")
            for name in ("acoustic", "semantic", "visual")
        }
        run_inference = st.button("Run local analysis", type="primary")

    uploaded_path: Path | None = None
    if input_mode == "Recorded call":
        uploaded = st.file_uploader("Upload a consented local video", type=["mp4", "avi", "mov", "mkv"])
        if uploaded is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as handle:
                handle.write(uploaded.getvalue())
                uploaded_path = Path(handle.name)
            st.video(uploaded.getvalue())
    else:
        camera_image = st.camera_input("Capture a webcam frame")
        if camera_image is not None:
            st.image(camera_image, caption="Webcam snapshot")
            st.info("Webcam snapshots are previewed locally. Use a recorded call for synchronized audio/video analysis.")

    if run_inference and input_mode == "Recorded call" and uploaded_path is not None:
        _run_recorded_analysis(st, uploaded_path, enabled)
    elif run_inference:
        st.warning("Provide a recorded call or capture a webcam snapshot first.")

    st.divider()
    st.subheader("Safety notice")
    st.info("Possible Digital Arrest Scam. Real police never arrest over video call or ask for money. Hang up and call 1930.")


def _run_recorded_analysis(st: Any, video_path: Path, enabled: dict[str, bool]) -> None:
    """Run the local pipeline and render video, timeline, badge, and explanations."""
    try:
        from src.fusion.fusion_model import FusionModel
        from src.pipeline.realtime import InputConfig, RealtimeInputPipeline, RealtimePipeline
        from src.utils.config import load_config
    except ImportError as exc:
        st.error(f"Pipeline dependencies are unavailable: {exc}")
        return

    config = load_config("configs/pipeline.yaml")
    acoustic_config = load_config("configs/acoustic.yaml")
    semantic_config = load_config("configs/semantic.yaml")
    visual_config = load_config("configs/visual.yaml")
    fusion_config = load_config("configs/fusion.yaml")
    branches = _build_branches(enabled, acoustic_config, semantic_config, visual_config, st)
    if not branches:
        st.warning("Enable at least one branch.")
        return

    input_config = InputConfig(
        source="file",
        video_path=str(video_path),
        target_fps=5.0,
        sample_rate=int(acoustic_config.get("sample_rate", 16000)),
        window_seconds=float(config.get("input", {}).get("chunk_seconds", 4.0)),
        overlap=float(config.get("input", {}).get("overlap", 0.5)),
    )
    fusion = FusionModel(
        mode=str(fusion_config.get("mode", "late")),
        branch_names=tuple(name for name, active in enabled.items() if active),
        embedding_dim=int(fusion_config.get("embedding_dim", 128)),
        hidden_dim=int(fusion_config.get("hidden_dim", 128)),
        device=str(fusion_config.get("device", "auto")),
    )
    pipeline = RealtimePipeline(
        branches=branches,
        fusion=fusion,
        input_pipeline=RealtimeInputPipeline(input_config),
        high_threshold=float(fusion_config.get("high_risk_threshold", 0.75)),
        medium_threshold=float(fusion_config.get("medium_risk_threshold", 0.45)),
        minimum_modalities=int(fusion_config.get("minimum_modalities_for_high", 2)),
        ema_alpha=float(fusion_config.get("ema_alpha", 0.35)),
        smoothing_window=int(fusion_config.get("window_size", 5)),
        alert_log_path=config.get("alerts", {}).get("log_path") if config.get("alerts", {}).get("enabled", True) else None,
    )

    progress = st.progress(0.0)
    events = []
    with st.status("Running offline branch inference...", expanded=True) as status:
        try:
            for event in pipeline.run():
                events.append(event)
                st.write(f"{event.level}: {event.score:.1f}/100 at {event.timestamp:.1f}s")
            status.update(label="Analysis complete", state="complete")
        except Exception as exc:
            status.update(label="Analysis failed", state="error")
            st.error(str(exc))
            return
        finally:
            progress.progress(1.0)
    if not events:
        st.warning("No complete synchronized chunks were available.")
        return

    latest = events[-1]
    columns = st.columns(2)
    with columns[0]:
        st.metric("Current risk", f"{latest.score:.1f}/100")
        st.markdown(_badge_html(latest.level), unsafe_allow_html=True)
    with columns[1]:
        st.subheader("Why this alert fired")
        st.write(latest.explanation)
    st.subheader("Risk timeline")
    st.line_chart({"risk_score": [event.score for event in events]})
    st.subheader("Branch evidence")
    for name, output in latest.branch_outputs.items():
        st.write(f"**{name.title()} — {output.score * 100.0:.1f}/100**")
        st.caption(output.explanation or "No explanation available.")


def _build_branches(enabled: dict[str, bool], acoustic: dict[str, Any], semantic: dict[str, Any], visual: dict[str, Any], st: Any) -> dict[str, Any]:
    branches: dict[str, Any] = {}
    try:
        if enabled.get("acoustic"):
            from src.acoustic.model import AcousticBranch
            branches["acoustic"] = AcousticBranch(acoustic)
        if enabled.get("semantic"):
            from src.semantic.infer import SemanticBranch
            branches["semantic"] = SemanticBranch(semantic)
        if enabled.get("visual"):
            from src.visual.model import VisualBranch
            branches["visual"] = VisualBranch(visual)
    except Exception as exc:
        st.error(f"Could not initialize a selected branch: {exc}")
    return branches


def _badge_html(level: str) -> str:
    colors = {"Low": "#198754", "Medium": "#fd7e14", "High": "#dc3545"}
    color = colors.get(level, "#6c757d")
    return f'<div style="background:{color};color:white;padding:10px 18px;border-radius:8px;display:inline-block;font-weight:700">{level} risk</div>'


if __name__ == "__main__":
    main()
