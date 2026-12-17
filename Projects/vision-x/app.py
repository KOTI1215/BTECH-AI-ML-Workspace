import io
import time

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from modules.analytics import (
    build_detections_dataframe,
    build_history_summary_df,
    plot_category_distribution,
    plot_category_donut,
    plot_confidence_distribution,
    plot_detection_timeline,
)
from modules.detector import (
    load_yolo_model,
    run_detection,
    validate_and_prepare_image,
)
from modules.sorting_simulator import (
    BIN_COLORS,
    DEFAULT_BIN_RULES,
    process_detections_for_sorting,
    render_conveyor_html,
)

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="VISION-X | AI Object Detection & Sorting",
    page_icon="🧿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# CYBER EMERALD + TEAL + VIOLET GLASSMORPHISM CSS
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', system-ui, sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at 12% 18%, rgba(16, 185, 129, 0.16), transparent 42%),
                    radial-gradient(circle at 88% 18%, rgba(139, 92, 246, 0.16), transparent 42%),
                    radial-gradient(circle at 50% 92%, rgba(20, 184, 166, 0.12), transparent 45%),
                    linear-gradient(180deg, #04070D 0%, #070C16 55%, #020408 100%);
        color: #F8FAFC;
    }

    section[data-testid="stSidebar"] {
        background: rgba(6, 10, 19, 0.9);
        border-right: 1px solid rgba(148, 163, 184, 0.14);
        backdrop-filter: blur(16px);
    }

    .vx-hero {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.72), rgba(16, 185, 129, 0.08));
        border: 1px solid rgba(52, 211, 153, 0.25);
        border-radius: 18px;
        padding: 28px 32px;
        margin-bottom: 24px;
        backdrop-filter: blur(14px);
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    }

    .vx-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #34D399 0%, #2DD4BF 45%, #A78BFA 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 6px 0;
        letter-spacing: -0.02em;
    }

    .vx-subtitle {
        color: #CBD5E1;
        font-size: 1rem;
        margin: 0;
    }

    .vx-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(52, 211, 153, 0.35);
        color: #6EE7B7;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 5px 12px;
        border-radius: 999px;
        margin-bottom: 12px;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }

    .vx-pulse {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #34D399;
        box-shadow: 0 0 10px #34D399;
        animation: pulse 1.8s infinite;
    }

    @keyframes pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.45; transform: scale(0.85); }
    }

    .vx-card {
        background: rgba(15, 23, 42, 0.58);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        padding: 20px;
        backdrop-filter: blur(12px);
        transition: all 0.25s ease;
        height: 100%;
    }

    .vx-card:hover {
        border-color: rgba(52, 211, 153, 0.45);
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(16, 185, 129, 0.14);
    }

    .vx-kpi-label {
        color: #94A3B8;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 8px;
        font-weight: 600;
    }

    .vx-kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.9rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.1;
    }

    .vx-kpi-sub {
        color: #34D399;
        font-size: 0.78rem;
        margin-top: 6px;
    }

    .vx-pill {
        display: inline-block;
        padding: 4px 12px;
        margin: 4px 6px 4px 0;
        border-radius: 999px;
        background: rgba(16, 185, 129, 0.16);
        border: 1px solid rgba(52, 211, 153, 0.35);
        color: #E2E8F0;
        font-size: 0.82rem;
        font-weight: 500;
    }

    .stButton > button {
        background: linear-gradient(90deg, #059669, #14B8A6);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.55rem 1.2rem;
        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        filter: brightness(1.12);
        box-shadow: 0 0 16px rgba(16, 185, 129, 0.4);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# SESSION STATE & MODEL CACHING
# -----------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None
if "latest_annotated" not in st.session_state:
    st.session_state.latest_annotated = None
if "sorting_queue" not in st.session_state:
    st.session_state.sorting_queue = []
if "sorting_output" not in st.session_state:
    st.session_state.sorting_output = None
if "settings" not in st.session_state:
    st.session_state.settings = {
        "model_name": "yolov8n.pt",
        "conf_threshold": 0.25,
        "iou_threshold": 0.45,
        "show_confidence": True,
        "box_thickness": 2,
    }


@st.cache_resource(show_spinner=False)
def get_cached_model(model_name: str):
    return load_yolo_model(model_name)


def get_total_detected_objects() -> int:
    return sum(item.get("total_objects", 0) for item in st.session_state.history)


def image_to_png_bytes(rgb_img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_img).save(buf, format="PNG")
    return buf.getvalue()


# -----------------------------------------------------------------------------
# LOAD MODEL
# -----------------------------------------------------------------------------
model_name = st.session_state.settings["model_name"]
with st.spinner(f"Initializing {model_name} vision engine..."):
    try:
        model = get_cached_model(model_name)
        model_ready = True
        num_classes = len(model.names)
        model_error = None
    except Exception as exc:
        model = None
        model_ready = False
        num_classes = 0
        model_error = str(exc)

# -----------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 8px 0 18px 0;">
            <div style="font-size: 1.5rem; font-weight: 800; letter-spacing: -0.02em;
                        background: linear-gradient(90deg, #34D399, #A78BFA);
                        -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                VISION-X
            </div>
            <div style="font-size: 0.78rem; color: #94A3B8;">
                AI Object Detection & Sorting Engine
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    status_color = "#10B981" if model_ready else "#EF4444"
    status_text = f"ONLINE · {model_name}" if model_ready else "OFFLINE"
    st.markdown(
        f"""
        <div style="background: rgba(15,23,42,0.7); border: 1px solid rgba(148,163,184,0.18);
                    border-radius: 12px; padding: 12px; margin-bottom: 18px;">
            <div style="font-size: 0.7rem; color: #94A3B8; text-transform: uppercase;">System Status</div>
            <div style="font-size: 0.85rem; color: {status_color}; font-weight: 600; margin-top: 4px;">
                ● {status_text}
            </div>
            <div style="font-size: 0.75rem; color: #CBD5E1; margin-top: 4px;">
                Categories: {num_classes} (COCO)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "Overview Dashboard",
            "Object Detection",
            "Smart Sorting Sim",
            "Detection Analytics",
            "Detection History",
            "Settings",
            "About Project",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    if st.button("Clear Session Data", use_container_width=True):
        st.session_state.history = []
        st.session_state.latest_result = None
        st.session_state.latest_annotated = None
        st.session_state.sorting_queue = []
        st.session_state.sorting_output = None
        st.rerun()

# -----------------------------------------------------------------------------
# PAGE: OVERVIEW DASHBOARD
# -----------------------------------------------------------------------------
if page == "Overview Dashboard":
    st.markdown(
        """
        <div class="vx-hero">
            <div class="vx-badge"><span class="vx-pulse"></span> AI Vision System Active</div>
            <div class="vx-title">VISION-X Control Center</div>
            <p class="vx-subtitle">
                Real-time YOLO computer vision detection paired with a software-simulated robotic sorting conveyor.
                Every metric below is computed strictly from live session detections—zero mock data.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not model_ready:
        st.error(f"Model failed to load: {model_error}")

    total_detected = get_total_detected_objects()
    latest = st.session_state.latest_result
    current_count = latest["total_objects"] if latest else 0

    if latest and latest["detections"]:
        top_det = max(latest["detections"], key=lambda d: d["confidence"])
        latest_label = f"{top_det['label'].title()}"
        latest_sub = f"{top_det['confidence']*100:.1f}% confidence"
    else:
        latest_label = "—"
        latest_sub = "Awaiting first scan"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="vx-card">
                <div class="vx-kpi-label">Total Detected Objects</div>
                <div class="vx-kpi-value">{total_detected}</div>
                <div class="vx-kpi-sub">{len(st.session_state.history)} scans this session</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="vx-card">
                <div class="vx-kpi-label">Latest Frame Objects</div>
                <div class="vx-kpi-value">{current_count}</div>
                <div class="vx-kpi-sub">Most recent inference</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="vx-card">
                <div class="vx-kpi-label">Supported Categories</div>
                <div class="vx-kpi-value">{num_classes}</div>
                <div class="vx-kpi-sub">Pretrained COCO classes</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="vx-card">
                <div class="vx-kpi-label">Latest Top Detection</div>
                <div class="vx-kpi-value" style="font-size:1.45rem;">{latest_label}</div>
                <div class="vx-kpi-sub">{latest_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([1.4, 1])
    with left:
        st.markdown("### Pipeline Overview")
        st.markdown(
            """
            <div class="vx-card">
                <p style="color:#CBD5E1; line-height:1.6;">
                    <b>1. Input</b> → Upload any JPG/PNG photo or capture a live webcam frame.<br>
                    <b>2. Real AI Detection</b> → Pretrained <code>YOLOv8n</code> runs neural network inference to locate objects and predict confidence scores.<br>
                    <b>3. Virtual Sorting</b> → Detected labels are routed across an animated software conveyor belt into configurable bins.<br>
                    <b>4. Analytics</b> → Interactive Plotly charts visualize real session statistics.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown("### Recent Activity")
        if st.session_state.history:
            summary_df = build_history_summary_df(st.session_state.history).tail(5)
            st.dataframe(
                summary_df[["Run #", "Total Objects", "Top Detection", "Latency (ms)"]],
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("No detections yet. Open **Object Detection** from the sidebar to run your first scan.")

# -----------------------------------------------------------------------------
# PAGE: OBJECT DETECTION
# -----------------------------------------------------------------------------
elif page == "Object Detection":
    st.markdown("## Object Detection Workspace")
    if not model_ready:
        st.error(f"YOLO model is not available: {model_error}")
        st.stop()

    col_mode, col_conf, col_iou = st.columns([1.2, 1, 1])
    with col_mode:
        input_mode = st.radio("Input Source", ["Upload Image", "Webcam Capture"], horizontal=True)
    with col_conf:
        conf_th = st.slider(
            "Confidence Threshold",
            0.10, 0.95,
            float(st.session_state.settings["conf_threshold"]),
            0.05,
        )
    with col_iou:
        iou_th = st.slider(
            "IoU Threshold",
            0.10, 0.95,
            float(st.session_state.settings["iou_threshold"]),
            0.05,
        )

    uploaded_file = None
    source_name = "image_upload"
    if input_mode == "Upload Image":
        uploaded_file = st.file_uploader(
            "Upload an image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
        )
        source_name = "image_upload"
    else:
        uploaded_file = st.camera_input("Capture a frame from your webcam")
        source_name = "webcam"

    if uploaded_file is not None:
        rgb_img, err = validate_and_prepare_image(uploaded_file)
        if err:
            st.error(err)
        else:
            if st.button("Run YOLO Detection", type="primary"):
                with st.spinner("Running YOLOv8 inference..."):
                    annotated_rgb, payload = run_detection(
                        model=model,
                        rgb_image=rgb_img,
                        conf_threshold=conf_th,
                        iou_threshold=iou_th,
                        show_confidence=st.session_state.settings["show_confidence"],
                        box_thickness=st.session_state.settings["box_thickness"],
                        source=source_name,
                    )
                    st.session_state.latest_annotated = annotated_rgb
                    st.session_state.latest_result = payload
                    st.session_state.history.append(payload)

            v1, v2 = st.columns(2)
            with v1:
                st.markdown("**Original Input**")
                st.image(rgb_img, use_container_width=True)
            with v2:
                st.markdown("**Annotated Output**")
                if st.session_state.latest_annotated is not None:
                    st.image(st.session_state.latest_annotated, use_container_width=True)
                else:
                    st.info("Click **Run YOLO Detection** above to inspect this image.")

    if st.session_state.latest_result is not None and st.session_state.latest_annotated is not None:
        res = st.session_state.latest_result
        st.markdown("---")
        m1, m2, m3 = st.columns(3)
        m1.metric("Objects Detected", res["total_objects"])
        m2.metric("Inference Latency", f"{res['latency_ms']} ms")
        m3.metric("Image Resolution", f"{res['image_size'][0]} × {res['image_size'][1]}")

        if res["category_counts"]:
            st.markdown("**Detected Category Counts:**")
            pills_html = "".join(
                f'<span class="vx-pill">{k.title()}: <b>{v}</b></span>'
                for k, v in res["category_counts"].items()
            )
            st.markdown(pills_html, unsafe_allow_html=True)

        a1, a2 = st.columns(2)
        with a1:
            png_bytes = image_to_png_bytes(st.session_state.latest_annotated)
            st.download_button(
                "Download Annotated Image (PNG)",
                data=png_bytes,
                file_name=f"vision_x_output_{int(time.time())}.png",
                mime="image/png",
                use_container_width=True,
            )
        with a2:
            if st.button("Send Detections to Sorting Simulator →", use_container_width=True):
                st.session_state.sorting_queue = list(res["detections"])
                st.session_state.sorting_output = process_detections_for_sorting(res["detections"])
                st.success("Sent to Smart Sorting Sim! Open it from the sidebar.")

        with st.expander("View Raw Detection Table"):
            if res["detections"]:
                st.dataframe(pd.DataFrame(res["detections"]), use_container_width=True, hide_index=True)
            else:
                st.write("No objects exceeded the confidence threshold.")

# -----------------------------------------------------------------------------
# PAGE: SMART SORTING SIMULATION
# -----------------------------------------------------------------------------
elif page == "Smart Sorting Sim":
    st.markdown("## Smart Sorting Simulation")
    st.caption("SOFTWARE SIMULATION — Visualizes how detected YOLO labels are routed by a robotic sorting line.")

    if not st.session_state.sorting_queue and st.session_state.latest_result:
        if st.session_state.latest_result.get("detections"):
            if st.button("Load Latest YOLO Detections into Conveyor"):
                st.session_state.sorting_queue = list(st.session_state.latest_result["detections"])
                st.session_state.sorting_output = process_detections_for_sorting(st.session_state.sorting_queue)
                st.rerun()

    col_a, col_b = st.columns([1, 1])
    with col_a:
        if st.button("Run / Refresh Sorting Simulation", use_container_width=True):
            if st.session_state.sorting_queue:
                st.session_state.sorting_output = process_detections_for_sorting(st.session_state.sorting_queue)
            else:
                st.warning("Queue is empty. Run Object Detection first.")
    with col_b:
        if st.button("Reset Simulation", use_container_width=True):
            st.session_state.sorting_queue = []
            st.session_state.sorting_output = None
            st.rerun()

    items_to_show = st.session_state.sorting_output["items"] if st.session_state.sorting_output else []
    st.markdown(render_conveyor_html(items_to_show), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.session_state.sorting_output:
        st.markdown("### Bin Routing Counts")
        bin_counts = st.session_state.sorting_output["bin_counts"]
        cols = st.columns(len(bin_counts))
        for col, (bin_name, count) in zip(cols, bin_counts.items()):
            color = BIN_COLORS.get(bin_name, "#64748B")
            with col:
                st.markdown(
                    f"""
                    <div class="vx-card" style="border-top: 3px solid {color}; text-align:center;">
                        <div class="vx-kpi-label">{bin_name}</div>
                        <div class="vx-kpi-value">{count}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with st.expander("View Configurable Sorting Rules"):
        rules_rows = [
            {"Sorting Bin": k, "Mapped COCO Labels": ", ".join(v)}
            for k, v in DEFAULT_BIN_RULES.items()
        ]
        st.dataframe(pd.DataFrame(rules_rows), hide_index=True, use_container_width=True)

# -----------------------------------------------------------------------------
# PAGE: DETECTION ANALYTICS
# -----------------------------------------------------------------------------
elif page == "Detection Analytics":
    st.markdown("## Detection Analytics")
    df = build_detections_dataframe(st.session_state.history)
    if df.empty:
        st.info("No detection data recorded yet. Run at least one scan in **Object Detection** to populate live Plotly charts.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_category_distribution(df), use_container_width=True)
        with c2:
            st.plotly_chart(plot_confidence_distribution(df), use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(plot_detection_timeline(st.session_state.history), use_container_width=True)
        with c4:
            st.plotly_chart(plot_category_donut(df), use_container_width=True)

# -----------------------------------------------------------------------------
# PAGE: DETECTION HISTORY
# -----------------------------------------------------------------------------
elif page == "Detection History":
    st.markdown("## Detection History")
    summary_df = build_history_summary_df(st.session_state.history)
    if summary_df.empty:
        st.info("Your session history is empty. Scans you run will be logged here in memory.")
    else:
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
        csv_data = summary_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Export History as CSV",
            data=csv_data,
            file_name="vision_x_history.csv",
            mime="text/csv",
        )

# -----------------------------------------------------------------------------
# PAGE: SETTINGS
# -----------------------------------------------------------------------------
elif page == "Settings":
    st.markdown("## Engine Settings")
    s = st.session_state.settings

    model_choice = st.selectbox(
        "Pretrained YOLO Model",
        ["yolov8n.pt", "yolov8s.pt"],
        index=0 if s["model_name"] == "yolov8n.pt" else 1,
        help="yolov8n.pt is fastest on CPU. yolov8s.pt is slightly more accurate but slower.",
    )
    def_conf = st.slider("Default Confidence Threshold", 0.10, 0.95, float(s["conf_threshold"]), 0.05)
    def_iou = st.slider("Default IoU Threshold", 0.10, 0.95, float(s["iou_threshold"]), 0.05)
    show_conf = st.toggle("Show confidence % on bounding boxes", value=s["show_confidence"])
    box_thick = st.slider("Bounding Box Thickness (px)", 1, 6, int(s["box_thickness"]))

    if st.button("Save Settings", type="primary"):
        st.session_state.settings = {
            "model_name": model_choice,
            "conf_threshold": def_conf,
            "iou_threshold": def_iou,
            "show_confidence": show_conf,
            "box_thickness": box_thick,
        }
        st.success("Settings saved!")
        st.rerun()

# -----------------------------------------------------------------------------
# PAGE: ABOUT PROJECT
# -----------------------------------------------------------------------------
elif page == "About Project":
    st.markdown("## About VISION-X")
    st.markdown(
        """
        <div class="vx-card">
            <h4 style="color:#34D399; margin-top:0;">Project Vision</h4>
            <p style="color:#CBD5E1; line-height:1.6;">
                <b>VISION-X</b> is a modular, portfolio-grade AI Computer Vision and Virtual Sorting platform
                built with Python, Streamlit, Ultralytics YOLOv8, OpenCV, Pandas, NumPy, and Plotly.
            </p>
            <h4 style="color:#34D399;">Real AI vs. Software Simulation</h4>
            <ul style="color:#CBD5E1; line-height:1.7;">
                <li><b>Object Detection (Real AI):</b> Pretrained <code>YOLOv8n</code> weights trained on the COCO dataset (80 classes).</li>
                <li><b>Analytics (Real Data):</b> All charts, counts, and latency metrics come directly from your session runs.</li>
                <li><b>Sorting Conveyor (Simulation):</b> A rule-based state machine animating how a robotic sorting line consumes AI outputs.</li>
            </ul>
            <h4 style="color:#34D399;">Model Limitations</h4>
            <ul style="color:#CBD5E1; line-height:1.7;">
                <li>Limited to 80 general COCO object categories (custom industrial parts require fine-tuning).</li>
                <li>Accuracy can drop under heavy occlusion, low light, or motion blur.</li>
                <li>Performs 2D bounding-box detection without 3D depth estimation.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Future Upgrades Roadmap")
    u1, u2 = st.columns(2)
    with u1:
        st.markdown(
            """
            <div class="vx-card">
                <h4 style="color:#34D399; margin-top:0;">Phase 2 · Vision & AI Upgrades</h4>
                <ul style="color:#CBD5E1; line-height:1.7;">
                    <li><b>Custom Fine-Tuned Weights:</b> Train YOLOv8 on industrial defects, PCBs, or waste-sorting datasets.</li>
                    <li><b>Multi-Object Tracking (ByteTrack / BoT-SORT):</b> Assign persistent IDs across video frames to prevent double-counting.</li>
                    <li><b>Real-Time Video Stream:</b> Process uploaded MP4 files and RTSP IP camera feeds via OpenCV.</li>
                    <li><b>Instance Segmentation (YOLOv8-seg):</b> Predict pixel masks for more accurate robotic grasping.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with u2:
        st.markdown(
            """
            <div class="vx-card">
                <h4 style="color:#A78BFA; margin-top:0;">Phase 3 · Robotics & Production</h4>
                <ul style="color:#CBD5E1; line-height:1.7;">
                    <li><b>Hardware Bridge (ROS 2 / Serial):</b> Publish sorting commands to an ESP32, Arduino, or robotic arm controller.</li>
                    <li><b>Edge Optimization (ONNX / TensorRT):</b> Export quantized models for Raspberry Pi or NVIDIA Jetson deployment.</li>
                    <li><b>Persistent Database:</b> Store detection logs and analytics in SQLite or PostgreSQL across sessions.</li>
                    <li><b>Batch Processing API:</b> Wrap inference in FastAPI for automated factory integration.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )