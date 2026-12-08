import subprocess
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

MODELS = {
    "Nano (fastest)": "yolo11n.pt",
    "Small": "yolo11s.pt",
    "Medium (more accurate, slower)": "yolo11m.pt",
}


@st.cache_resource
def get_model(weights):
    return YOLO(weights)


def detection_rows(result, source):
    rows = []
    for box in result.boxes:
        x1, y1, x2, y2 = (round(v) for v in box.xyxy[0].tolist())
        rows.append({
            "source": source,
            "class": result.names[int(box.cls[0])],
            "confidence": round(float(box.conf[0]), 3),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        })
    return rows


def to_png(bgr):
    return cv2.imencode(".png", bgr)[1].tobytes()


def process_video(input_path, weights, predict_args, plot_args, track, stride, on_progress):
    """Annotate a video. Returns (mp4 bytes, per-frame counts, unique objects per class)."""
    # A fresh model per video, so tracker IDs never carry over between runs or users
    model = YOLO(weights)
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError("Could not open this video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    with tempfile.TemporaryDirectory() as folder:
        raw = str(Path(folder) / "raw.mp4")
        final = str(Path(folder) / "final.mp4")
        writer = None
        timeline, seen = [], {}
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % stride == 0:
                if track:
                    result = model.track(frame, persist=True, **predict_args)[0]
                else:
                    result = model.predict(frame, **predict_args)[0]
                names = [result.names[int(c)] for c in result.boxes.cls]
                if track and result.boxes.id is not None:
                    for name, track_id in zip(names, result.boxes.id.int().tolist()):
                        seen.setdefault(name, set()).add(track_id)
                counts = pd.Series(names, dtype=str).value_counts().to_dict()
                timeline.append({"time (s)": round(index / fps, 2), **counts})
                annotated = result.plot(**plot_args)
                if writer is None:
                    height, width = annotated.shape[:2]
                    writer = cv2.VideoWriter(
                        raw, cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (width, height))
                writer.write(annotated)
            index += 1
            on_progress(min(index / total, 1.0))
        cap.release()
        if writer is None:
            raise ValueError("No frames could be read from this video.")
        writer.release()

        # Browsers can't play OpenCV's mp4v output, so convert to H.264
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", raw,
             "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", final],
            check=True,
        )
        video = Path(final).read_bytes()

    table = pd.DataFrame(timeline).fillna(0).set_index("time (s)")
    unique = {name: len(ids) for name, ids in seen.items()}
    return video, table, unique


def show_images(files, model, predict_args, plot_args):
    all_rows = []
    for i, file in enumerate(files):
        name = getattr(file, "name", "webcam.jpg")
        try:
            image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        except OSError:
            st.error(f"{name} is not a readable image.")
            continue
        result = model.predict(image, **predict_args)[0]
        annotated = result.plot(**plot_args)
        rows = detection_rows(result, name)
        all_rows += rows

        st.subheader(name)
        left, right = st.columns(2, border=True)
        left.image(image, caption="Original", width="stretch")
        right.image(annotated, channels="BGR", caption="Detections", width="stretch")
        speed = sum(result.speed.values())
        st.caption(f"{len(rows)} objects found in {speed:.0f} ms")
        st.download_button(
            "Download annotated image", to_png(annotated),
            file_name=f"{Path(name).stem}_detected.png", mime="image/png",
            key=f"image_{i}", on_click="ignore")

    st.header("Detection summary")
    if not all_rows:
        st.info("No objects detected with the current settings.")
        return
    df = pd.DataFrame(all_rows)
    counts = df["class"].value_counts()
    a, b, c = st.columns(3)
    a.metric("Objects", len(df), border=True)
    b.metric("Classes", len(counts), border=True)
    c.metric("Average confidence", f"{df['confidence'].mean():.0%}", border=True)
    chart_tab, data_tab = st.tabs(["Chart", "Data"])
    chart_tab.bar_chart(counts)
    data_tab.dataframe(df, width="stretch", hide_index=True)
    st.download_button(
        "Download results (CSV)", df.to_csv(index=False),
        file_name="detections.csv", mime="text/csv", on_click="ignore")


def main():
    st.set_page_config(page_title="Vision Detect", page_icon=":material/center_focus_strong:",
                       layout="wide")
    st.title("Vision Detect")
    st.caption("Object detection, tracking and counting, powered by YOLO11")
    st.divider()

    st.sidebar.title("Settings")
    weights = MODELS[st.sidebar.selectbox("Model size", list(MODELS))]
    model = get_model(weights)

    conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.35, 0.05)
    iou = st.sidebar.slider("Overlap (IoU) threshold", 0.1, 0.9, 0.7, 0.05,
                            help="Lower values remove more overlapping boxes.")
    imgsz = st.sidebar.select_slider(
        "Inference image size", options=[320, 416, 512, 640, 768, 960], value=640)
    chosen = st.sidebar.multiselect(
        "Only detect these classes", list(model.names.values()),
        placeholder="All classes")

    with st.sidebar.expander("Display options"):
        plot_args = {
            "labels": st.checkbox("Show labels", True),
            "conf": st.checkbox("Show confidence", True),
            "line_width": st.slider("Box thickness", 1, 8, 2),
        }
    class_ids = [i for i, n in model.names.items() if n in chosen] or None
    predict_args = {"conf": conf, "iou": iou, "imgsz": imgsz,
                    "classes": class_ids, "verbose": False}

    kind = st.segmented_control("Input type", ["Images", "Webcam", "Video"],
                                default="Images", required=True)

    if kind == "Images":
        files = st.file_uploader("Choose images", type=["jpg", "jpeg", "png"],
                                 accept_multiple_files=True)
        if files:
            show_images(files, model, predict_args, plot_args)
        else:
            st.info("Upload one or more JPG or PNG images to begin.")

    elif kind == "Webcam":
        shot = st.camera_input("Take a photo")
        if shot:
            show_images([shot], model, predict_args, plot_args)

    else:
        upload = st.file_uploader("Choose a video", type=["mp4", "mov", "avi"])
        track = st.checkbox("Track and count unique objects", True)
        stride = st.slider("Process every Nth frame", 1, 10, 1,
                           help="Higher is faster but less smooth.")
        if not upload:
            st.info("Upload an MP4, MOV or AVI video to begin.")
            return
        # Keep the output across reruns, and drop it when the file or settings change
        settings = (upload.file_id, weights, str(predict_args), str(plot_args), track, stride)
        if st.button("Process video", type="primary"):
            progress = st.progress(0.0, text="Processing video...")
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / f"input{Path(upload.name).suffix}"
                path.write_bytes(upload.getbuffer())
                try:
                    output = process_video(
                        str(path), weights, predict_args, plot_args, track, stride,
                        lambda p: progress.progress(p, text="Processing video..."))
                    st.session_state["video"] = (settings, output)
                except (ValueError, subprocess.CalledProcessError) as error:
                    st.error(str(error))
            progress.empty()

        saved = st.session_state.get("video")
        if not saved or saved[0] != settings:
            return
        video, table, unique = saved[1]
        st.video(video)
        st.download_button("Download annotated video", video,
                           file_name="yolo11_output.mp4", mime="video/mp4", on_click="ignore")
        if unique:
            st.subheader("Unique objects tracked")
            for column, (name, count) in zip(st.columns(len(unique)), unique.items()):
                column.metric(name.title(), count, border=True)
        if not table.empty and len(table.columns):
            st.subheader("Objects over time")
            st.line_chart(table)
            st.download_button("Download counts (CSV)", table.to_csv(),
                               file_name="video_counts.csv", mime="text/csv", on_click="ignore")
        else:
            st.info("No objects detected with the current settings.")


if __name__ == "__main__":
    main()