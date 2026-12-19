import io
import time
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from concurrent.futures import ProcessPoolExecutor
from image_processing import apply_serial, apply_parallel, calculate_metrics
from PIL import Image, ImageOps

@st.cache_resource
def get_process_pool(process_count):
    return ProcessPoolExecutor(max_workers=process_count)

st.set_page_config(
    page_title="PIXORA",
    page_icon="converted_icon (3).ico",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------- Dark pink & black visual identity ----------------
st.markdown("""
<style>
    :root {
        --bg: #0b090d; --panel: #171219; --card: #211923;
        --pink: #f06aa8; --pink-light: #ff9bc8; --pink-dark: #bd3f7b;
        --text: #f8edf3; --muted: #c5aebb; --border: #493042;
    }
    .stApp, [data-testid="stAppViewContainer"] { background: var(--bg); color: var(--text); }
    [data-testid="stHeader"] { background: rgba(11,9,13,.96); }
    h1,h2,h3,h4,h5,h6 { color: var(--pink-light) !important; }
    p,label,span,li,.stMarkdown,[data-testid="stCaptionContainer"] { color: var(--text); }
    [data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li { color: var(--text); }
    .hero {
        background: linear-gradient(135deg,#261421,#120e14 78%);
        border: 1px solid var(--pink-dark); border-radius: 24px;
        padding: 34px 36px; margin: 12px 0 24px;
    }
    .hero-title { color: var(--pink-light); font-size: 2.2rem; font-weight: 800; }
    .hero-sub { color: #e0c5d3; font-size: 1.08rem; }
    .step-pill {
        display:inline-block; background:#3a1c2d; color:var(--pink-light);
        border:1px solid var(--pink-dark); border-radius:30px;
        padding:7px 15px; font-weight:700; margin-bottom:12px;
    }
    [data-testid="stMetric"] {
        background:var(--card); border:1px solid var(--border);
        padding:14px; border-radius:14px;
    }
    [data-testid="stMetricLabel"] { color:var(--muted) !important; }
    [data-testid="stMetricValue"] { color:var(--pink-light) !important; }
    div.stButton > button, div.stDownloadButton > button {
        background:var(--pink-dark); color:white; border:1px solid var(--pink);
        border-radius:12px; min-height:2.8rem; font-weight:700;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        background:var(--pink); color:#160d13; border:1px solid var(--pink-light);
    }
    [data-testid="stFileUploader"] {
        background:var(--panel); border:1px dashed var(--pink);
        border-radius:16px; padding:12px;
    }
    [data-testid="stFileUploader"] section {
        background:#211923; border:1px solid var(--border); border-radius:12px;
    }
    [data-testid="stFileUploader"] button {
        background:#3a1c2d; color:var(--pink-light); border:1px solid var(--pink-dark);
    }
    [data-baseweb="select"] > div,[data-baseweb="input"] > div,[data-baseweb="textarea"] > div {
        background:var(--panel); color:var(--text); border-color:var(--border);
    }
    [data-baseweb="popover"],[data-baseweb="menu"] { background:var(--panel); color:var(--text); }
    [role="radiogroup"] label,[data-testid="stCheckbox"] label { color:var(--text) !important; }
    [data-testid="stAlert"] { background:#211923; border:1px solid var(--border); color:var(--text); }
    hr { border-color:var(--border); }
    .footer {
        text-align:center; color:var(--muted); font-size:.92rem;
        padding:22px 0 8px; border-top:1px solid var(--border); margin-top:42px;
    }
    .footer b { color:var(--pink-light); }
    .soft-card {
        background:var(--card); border:1px solid var(--border);
        border-radius:16px; padding:18px;
    }
    [data-testid="stImage"] img { border:1px solid var(--border); border-radius:12px; }
</style>
""", unsafe_allow_html=True)

# ---------------- State ----------------
if "screen" not in st.session_state:
    st.session_state.screen = "home"
if "results" not in st.session_state:
    st.session_state.results = None
if "uploaded_bytes" not in st.session_state:
    st.session_state.uploaded_bytes = None

def go(screen):
    st.session_state.screen = screen
    st.rerun()

def footer():
    st.markdown(
        '<div class="footer">Developer By:<br><b>Haneen Shafia &amp; Samah Najib</b></div>',
        unsafe_allow_html=True,
    )

def image_to_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()

# Progress indicator - direct linear flow, no navigation menu
if st.session_state.screen == "input":
    st.markdown('<span class="step-pill">STEP 1 OF 2 · IMAGE & SETTINGS</span>', unsafe_allow_html=True)
elif st.session_state.screen == "results":
    st.markdown('<span class="step-pill">STEP 2 OF 2 · COMPARISON RESULTS</span>', unsafe_allow_html=True)

# ---------------- Screen 1: Home ----------------
if st.session_state.screen == "home":
    st.markdown("""
    <div class="hero">
      <div class="hero-title">PIXORA</div>
      
      <p class="hero-sub">
        Every Pixel Tells A Beautiful Story. </br>
        Explore how parallel computing can process an image and compare its
        performance with traditional serial processing.
      </p>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        st.subheader("Welcome!")
        st.write(
            "Upload an image, choose an effect, and run the same task using "
            "Serial Processing and Parallel Processing. Then compare the "
            "execution time, Speedup, and Efficiency."
        )
        st.markdown("#### What this application does")
        st.markdown(
            "- Provides four image effects, background removal, and an ICO converter.\n"
            "- Compares one process with 2 or 4 parallel processes for supported effects.\n"
            "- Displays processed images and performance measurements."
        )
        if st.button("Start Processing  →", use_container_width=True):
            go("input")
    with right:
        
        st.markdown("### Project overview")
        st.metric("Processing methods", "Serial & Parallel")
        st.metric("Parallel options", "2 or 4 Processes")
        st.metric("Performance measures", "Time · Speedup · Efficiency")
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------- Screen 2: Upload + settings ----------------
elif st.session_state.screen == "input":
    st.title("Prepare Your Image")
    st.write("Upload your image and choose the processing settings.")

    uploaded = st.file_uploader(
        "Choose an image from your device",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
    )

    if uploaded is not None:
        st.session_state.uploaded_bytes = uploaded.getvalue()

    if st.session_state.uploaded_bytes:
        try:
            original_rgba = Image.open(io.BytesIO(st.session_state.uploaded_bytes)).convert("RGBA")
            original = original_rgba.convert("RGB")
            width, height = original.size
            file_size_kb = len(st.session_state.uploaded_bytes) / 1024

            st.markdown("### Your image")
            img_col, info_col = st.columns([1.25, 0.75], gap="large")
            with img_col:
                st.image(original, width=460)
            with info_col:
                st.metric("Width", f"{width} px")
                st.metric("Height", f"{height} px")
                st.metric("File size", f"{file_size_kb:.1f} KB")

            st.markdown("---")
            st.markdown("### Processing settings")
            settings_col1, settings_col2 = st.columns(2)
            with settings_col1:
                effect_label = st.selectbox(
                    "Choose image effect",
                    ["Grayscale", "Brightness", "Blur", "Edge Detection", "Remove Background", "Image to ICO Converter"],
                )
            with settings_col2:
                if effect_label in ("Remove Background", "Image to ICO Converter"):
                    process_count = None
                    if effect_label == "Image to ICO Converter":
                        st.info("Personal tool: convert your image into a Windows .ico icon.")
                else:
                    process_count = st.radio(
                        "Number of parallel processes",
                        [2, 4],
                        horizontal=True,
                        format_func=lambda n: f"{n} Processes",
                    )

            brightness = 1.35
            if effect_label == "Brightness":
                brightness = st.slider(
                    "Brightness level", 0.2, 2.5, 1.35, 0.05
                )

            if effect_label == "Image to ICO Converter":
                st.markdown("### Icon Settings")
                icon_size = st.selectbox(
                    "Icon Size",
                    [16, 32, 48, 64, 128, 256],
                    index=5,
                    format_func=lambda size: f"{size} × {size}",
                )
                st.caption("The image keeps its proportions. Transparent areas remain transparent when supported by the source image.")
            elif effect_label == "Remove Background":
                st.info(
                    "Background removal runs only in Serial mode on the complete image "
                    "to preserve subject edges and output quality. It is a personal utility "
                    "and is not included in the course performance comparison."
                )
            else:
                st.info(
                    "The program applies the same effect to the same image in both methods. "
                    "Parallel timing includes splitting, task transfer, processing, and "
                    "reassembly; worker startup is performed before the timed interval "
                    "and workers are reused for later runs."
                )

            back_col, next_col = st.columns([1, 2])
            with back_col:
                if st.button("← Back to Home", use_container_width=True):
                    go("home")
            with next_col:
                action_label = "Convert to ICO" if effect_label == "Image to ICO Converter" else "Process Image & View Results  →"
                if st.button(action_label, use_container_width=True):
                    effect_map = {
                        "Grayscale": "grayscale",
                        "Brightness": "brightness",
                        "Blur": "blur",
                        "Edge Detection": "edge",
                        "Remove Background": "remove_background",
                    }
                    try:
                        if effect_label == "Image to ICO Converter":
                            with st.spinner("Creating your ICO icon..."):
                                # Fit the source inside a transparent square without distortion.
                                icon_source = original_rgba.copy()
                                icon_source.thumbnail((icon_size, icon_size), Image.Resampling.LANCZOS)
                                icon_canvas = Image.new("RGBA", (icon_size, icon_size), (0, 0, 0, 0))
                                x = (icon_size - icon_source.width) // 2
                                y = (icon_size - icon_source.height) // 2
                                icon_canvas.alpha_composite(icon_source, (x, y))
                                ico_buffer = io.BytesIO()
                                ico_canvas = icon_canvas.copy()
                                ico_canvas.save(
                                    ico_buffer,
                                    format="ICO",
                                    sizes=[(icon_size, icon_size)],
                                )
                                st.session_state.ico_bytes = ico_buffer.getvalue()
                                st.session_state.ico_preview = image_to_bytes(icon_canvas)
                                st.session_state.ico_size = icon_size
                        elif effect_label == "Remove Background":
                            with st.spinner("Removing image background..."):
                                t0 = time.perf_counter()
                                serial_image = apply_serial(
                                    original, effect_map[effect_label], brightness
                                )
                                serial_time = time.perf_counter() - t0

                                st.session_state.results = {
                                    "effect": effect_label,
                                    "process_count": None,
                                    "original_image": original.copy(),
                                    "serial_image": serial_image,
                                    "serial_time": serial_time,
                                    "parallel_time": None,
                                    "speedup": None,
                                    "efficiency": None,
                                    "serial_only": True,
                                }
                        else:
                            with st.spinner("Preparing workers and running serial and parallel processing..."):
                                # Reuse worker processes between Streamlit reruns.
                                # Pool startup is intentionally outside the timed interval.
                                process_pool = get_process_pool(process_count)
                                t0 = time.perf_counter()
                                serial_image = apply_serial(
                                    original, effect_map[effect_label], brightness
                                )
                                serial_time = time.perf_counter() - t0

                                t1 = time.perf_counter()
                                parallel_image = apply_parallel(
                                    original, effect_map[effect_label], brightness, process_count,
                                    executor=process_pool,
                                )
                                parallel_time = time.perf_counter() - t1

                                metrics = calculate_metrics(
                                    serial_time, parallel_time, process_count
                                )
                                st.session_state.results = {
                                    "effect": effect_label,
                                    "process_count": process_count,
                                    "original_image": original.copy(),
                                    "serial_image": serial_image,
                                    "parallel_image": parallel_image,
                                    "serial_time": serial_time,
                                    "parallel_time": parallel_time,
                                    "speedup": metrics["speedup"],
                                    "efficiency": metrics["efficiency"],
                                    "serial_only": False,
                                }
                        if effect_label != "Image to ICO Converter":
                            go("results")
                    except Exception as exc:
                        st.error(f"Processing failed: {exc}")
                if effect_label == "Image to ICO Converter" and st.session_state.get("ico_bytes"):
                    if st.session_state.get("ico_size") == icon_size:
                        st.success(f"Your {icon_size} × {icon_size} icon is ready!")
                        st.image(st.session_state.ico_preview, caption="ICO Preview", width=220)
                        st.download_button(
                            "Download ICO",
                            data=st.session_state.ico_bytes,
                            file_name="converted_icon.ico",
                            mime="image/x-icon",
                            use_container_width=True,
                        )
                    else:
                        st.session_state.ico_bytes = None
        except Exception as exc:
            st.error(f"Could not read this image: {exc}")
    else:
        st.info("Upload an image first. The processing settings will appear after upload.")
        if st.button("← Back to Home"):
            go("home")

# ---------------- Screen 3: Results + analysis ----------------
elif st.session_state.screen == "results":
    result = st.session_state.results
    if not result:
        st.warning("There are no results yet. Please upload an image first.")
        if st.button("Go to image upload"):
            go("input")
    else:
        st.title("Processing Results")
        st.write(
            f"**Effect:** {result['effect']}  ·  "
            f"**Parallel processes:** {result['process_count']}"
        )

        if result.get("serial_only", False):
            st.markdown("### Background Removal Result")
            original_col, output_col = st.columns(2, gap="medium")
            with original_col:
                st.subheader("Original Image")
                st.image(result["original_image"], use_container_width=True)
            with output_col:
                st.subheader("Background Removed")
                st.image(result["serial_image"], use_container_width=True)
                st.metric("Serial Execution Time", f"{result['serial_time']:.5f} sec")
                st.download_button(
                    "Download Transparent PNG",
                    image_to_bytes(result["serial_image"]),
                    file_name="background_removed.png",
                    mime="image/png",
                    use_container_width=True,
                )
            st.success(
                "Background removal completed in Serial mode. "
                "The output keeps a transparent background (PNG)."
            )
        else:
            st.markdown("### Image Comparison")
            original_col, serial_col, parallel_col = st.columns(3, gap="medium")
            with original_col:
                st.subheader("Original Image")
                st.image(result["original_image"], use_container_width=True)
                st.caption("Before processing")
            with serial_col:
                st.subheader("Serial Result")
                st.image(result["serial_image"], use_container_width=True)
                st.metric("Execution Time", f"{result['serial_time']:.5f} sec")
                st.download_button(
                    "Download Serial",
                    image_to_bytes(result["serial_image"]),
                    file_name="serial_result.png",
                    mime="image/png",
                    use_container_width=True,
                )
            with parallel_col:
                st.subheader(f"Parallel Result · {result['process_count']}P")
                st.image(result["parallel_image"], use_container_width=True)
                st.metric("Execution Time", f"{result['parallel_time']:.5f} sec")
                st.download_button(
                    "Download Parallel",
                    image_to_bytes(result["parallel_image"]),
                    file_name="parallel_result.png",
                    mime="image/png",
                    use_container_width=True,
                )

            st.markdown("---")
            st.subheader("Performance Analysis")
            m1, m2 = st.columns(2)
            m1.metric("Speedup", f"{result['speedup']:.6f}×")
            m2.metric("Efficiency", f"{result['efficiency']:.4f}%")

            comparison = pd.DataFrame({
                "Method": ["Serial (1 process)", f"Parallel ({result['process_count']} processes)"],
                "Execution Time (seconds)": [result["serial_time"], result["parallel_time"]],
            })
            fig, ax = plt.subplots(figsize=(8.0, 2.8))
            bars = ax.bar(
                comparison["Method"],
                comparison["Execution Time (seconds)"],
                color=["#f6a0c7", "#d94f91"],
                width=0.52,
            )
            fig.patch.set_facecolor("#171219")
            ax.set_facecolor("#171219")
            ax.set_ylabel("Execution Time (seconds)", color="#f8edf3")
            ax.set_title("Serial vs Parallel Processing", color="#ff9bc8")
            ax.tick_params(axis="x", colors="#f8edf3")
            ax.tick_params(axis="y", colors="#f8edf3")
            ax.spines["bottom"].set_color("#493042")
            ax.spines["left"].set_color("#493042")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", alpha=0.22, color="#c5aebb")
            for bar, val in zip(bars, comparison["Execution Time (seconds)"]):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                        f"{val:.5f}s", ha="center", va="bottom", color="#f8edf3")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=False)
            plt.close(fig)

            if result["parallel_time"] < result["serial_time"]:
                st.success("Parallel processing was faster in this test.")
            else:
                st.warning(
                    "Parallel processing was not faster in this test. Process startup "
                    "and splitting overhead can outweigh the benefit, especially for small images."
                )

            st.caption(
                "Speedup = Serial Time ÷ Parallel Time. "
                "Efficiency = (Speedup ÷ Number of Processes) × 100."
            )

        st.markdown("---")
        back_col, again_col = st.columns(2)
        with back_col:
            if st.button("← Change Image or Settings", use_container_width=True):
                go("input")
        with again_col:
            if st.button("Start New Comparison", use_container_width=True):
                st.session_state.results = None
                st.session_state.uploaded_bytes = None
                go("input")

footer()
