"""FoodGuard AI — produce type and freshness inference (Streamlit)."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image

from foodguard.inference import DEFAULT_CHECKPOINT, load_checkpoint, predict_image
from foodguard.produce_labels import load_label_mapping, produce_class_names
from foodguard.validate import inspect_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = (PROJECT_ROOT / DEFAULT_CHECKPOINT).resolve()

DISCLAIMER = (
    "FoodGuard AI estimates visible produce type and apparent freshness from a single photo. "
    "Scores are **model confidence**, not calibrated probabilities. "
    "This is not a food safety certification — internal spoilage, contamination, and storage history "
    "cannot be assessed from images alone."
)

LIMITATION = (
    "Results may vary with lighting, blur, occlusion, background clutter, and produce not represented "
    "in the Freshness44 training domain."
)

MODEL_DISPLAY_NAME = "EfficientNet-B0"


def main() -> None:
    st.set_page_config(
        page_title="FoodGuard AI",
        page_icon="🥬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _header()
    checkpoint_path = _sidebar()
    image_column, result_column = st.columns((1, 1), gap="large")

    upload = st.file_uploader(
        "Upload a produce photo (JPG, JPEG, or PNG)",
        type=["jpg", "jpeg", "png"],
        help="Single object photos work best. Minimum size enforced by the validator.",
    )
    image: Image.Image | None = None
    with image_column:
        if upload is not None:
            image = _read_upload(upload.name, upload.getvalue())
            if image is not None:
                st.image(image, caption="Uploaded image", use_container_width=True)
                st.caption(
                    "Preprocessing: RGB conversion → letterbox pad → 224×224 bilinear resize → "
                    "ImageNet normalization (same as training/evaluation)."
                )

    analyze = st.button("Analyze image", type="primary", disabled=upload is None)

    with result_column:
        if upload is None:
            st.info("Upload an image, then click **Analyze image**.")
        elif image is None:
            pass
        elif analyze:
            _run_inference(checkpoint_path, image)
        else:
            st.info("Click **Analyze image** to run the model.")

    st.warning(DISCLAIMER)
    st.caption(LIMITATION)


def _header() -> None:
    st.title("FoodGuard AI")
    st.markdown(
        "AI-powered **produce type** (21 classes) and **freshness** (Fresh / Rotten) detection "
        "from a single image — academic demo built on the Freshness44 multi-task model."
    )


def _sidebar() -> Path:
    st.sidebar.header("Model")
    st.sidebar.markdown(f"**{MODEL_DISPLAY_NAME}** (Phase 13 best checkpoint)")
    path_field = st.sidebar.text_input(
        "Checkpoint path",
        value=str(DEFAULT_CKPT),
        help="Default: EfficientNet-B0 best.pt from Phase 13. Other checkpoints are not modified.",
    )
    resolved = Path(path_field.strip()).expanduser()
    if not resolved.is_absolute():
        resolved = (PROJECT_ROOT / resolved).resolve()
    st.sidebar.caption(f"Resolved path: `{resolved}`")

    mapping = load_label_mapping()
    names = produce_class_names(mapping)
    st.sidebar.header("Produce classes (21)")
    st.sidebar.write(", ".join(names))
    st.sidebar.header("Runtime")
    if not resolved.is_file():
        st.sidebar.error("Checkpoint file not found at the path above.")
    return resolved


def _read_upload(filename: str, data: bytes) -> Image.Image | None:
    try:
        return inspect_image(filename, data, enforce_upload_limit=True)
    except ValueError as exc:
        st.error(str(exc))
        return None


def _run_inference(checkpoint_path: Path, image: Image.Image) -> None:
    if not checkpoint_path.is_file():
        st.error(f"Checkpoint not found: {checkpoint_path}")
        return
    try:
        with st.spinner("Loading model and running inference…"):
            mtime = checkpoint_path.stat().st_mtime_ns
            model, payload, device = _load_cached(str(checkpoint_path), mtime)
            prediction = predict_image(model, image, payload, device)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        st.error(f"Inference failed: {exc}")
        return

    _show_prediction(
        {
            "prediction": prediction,
            "payload": payload,
            "device": str(device),
        }
    )


def _show_prediction(bundle: dict) -> None:
    prediction = bundle["prediction"]
    payload = bundle["payload"]
    device = bundle["device"]
    produce = prediction["produce"]
    freshness = prediction["freshness"]

    st.subheader("Prediction results")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### Produce classification")
        st.metric(
            label="Predicted produce",
            value=_format_label(str(produce["label"])),
        )
        st.write(f"Model confidence: **{float(produce['confidence']):.1%}**")
        st.progress(min(1.0, float(produce["confidence"])))
        st.markdown("**Top 3 produce predictions**")
        for label, score in produce.get("top_k", [])[:3]:
            st.caption(f"{_format_label(label)} — {score:.1%}")

    with col_b:
        st.markdown("#### Freshness classification")
        fresh_label = str(freshness["label"])
        _freshness_badge(fresh_label)
        st.write(f"Model confidence: **{float(freshness['confidence']):.1%}**")
        st.progress(min(1.0, float(freshness["confidence"])))

    st.caption(
        f"Model: {payload.get('model_name', MODEL_DISPLAY_NAME)} · "
        f"Device: {device} · Inference: {float(prediction['inference_ms']):.1f} ms"
    )


def _format_label(name: str) -> str:
    return name.replace("_", " ").title()


def _freshness_badge(label: str) -> None:
    normalized = label.strip().lower()
    if normalized == "fresh":
        st.success(f"Prediction: **Fresh**")
    elif normalized == "rotten":
        st.error(f"Prediction: **Rotten**")
    else:
        st.subheader(_format_label(label))


@st.cache_resource
def _load_cached(path: str, modified_ns: int) -> tuple[object, dict[str, object], object]:
    if modified_ns < 0:
        raise FileNotFoundError(path)
    return load_checkpoint(Path(path))


if __name__ == "__main__":
    main()