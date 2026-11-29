
import streamlit as st
import os
import subprocess
import zipfile
import tempfile
import re
from faster_whisper import WhisperModel

st.set_page_config(
    page_title="CLIP AI",
    page_icon="🎬",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: #101010;
    color: white;
}
h1, h2, h3 { color: #ff8c00; }
.stButton button {
    background: #ff8c00;
    color: black;
    font-weight: bold;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.title("🎬 CLIP AI")
st.caption("Turn long podcasts into short videos automatically")

st.markdown("### 📁 Upload your podcast")

video = st.file_uploader(
    "Upload an authorized MP4 video",
    type=["mp4", "mov", "mkv", "webm"]
)

count = st.slider(
    "How many clips?",
    min_value=1,
    max_value=10,
    value=5
)

duration = st.slider(
    "Clip duration (seconds)",
    min_value=20,
    max_value=60,
    value=40
)

@st.cache_resource
def load_model():
    return WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )

def run(cmd):
    result = subprocess.run(
        cmd, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-2000:])
    return result

def make_srt(segments, start, end, path):
    def stamp(t):
        t = max(0, t)
        h = int(t // 3600)
        m = int((t % 3600) // 60)
        s = int(t % 60)
        ms = int((t - int(t)) * 1000)
        return f"{h:02}:{m:02}:{s:02},{ms:03}"

    rows = []
    n = 1
    for seg in segments:
        a = max(seg.start, start)
        b = min(seg.end, end)
        if b <= a:
            continue
        rows.append(
            f"{n}\n{stamp(a-start)} --> {stamp(b-start)}\n"
            f"{seg.text.strip()}\n"
        )
        n += 1

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(rows))

def highlight_score(text):
    words = re.findall(r"\w+", text.lower())
    exciting = [
        "लेकिन", "क्योंकि", "सच", "सीख", "गलती",
        "success", "secret", "amazing", "important",
        "believe", "money", "life", "never", "best",
        "mistake", "problem", "reason", "लेकिन"
    ]
    score = sum(text.lower().count(w) for w in exciting)
    return score + min(len(words), 100) / 20

if st.button("🚀 Generate AI Clips", disabled=(video is None)):
    work = tempfile.mkdtemp()
    source = os.path.join(work, "source.mp4")
    output = os.path.join(work, "clips")
    os.makedirs(output)

    with open(source, "wb") as f:
        f.write(video.getbuffer())

    try:
        st.info("Step 1/3: AI is understanding your podcast...")
        model = load_model()
        segments, info = model.transcribe(
            source,
            beam_size=3,
            vad_filter=True
        )
        segments = list(segments)

        if not segments:
            st.error("No speech detected in this video.")
            st.stop()

        total = max(s.end for s in segments)

        st.info("Step 2/3: Finding interesting moments...")
        candidates = []

        for start in range(0, int(total), 15):
            end = min(start + duration, total)
            if end - start < duration * 0.7:
                continue

            selected = [
                s for s in segments
                if s.start < end and s.end > start
            ]
            text = " ".join(s.text for s in selected)

            if len(text.split()) < 15:
                continue

            score = highlight_score(text)
            candidates.append((score, start, end, text))

        candidates.sort(reverse=True)

        chosen = []
        for item in candidates:
            _, start, end, _ = item
            if all(
                end <= old[1] or start >= old[2]
                for old in chosen
            ):
                chosen.append(item)
            if len(chosen) >= count:
                break

        if not chosen:
            st.error("Not enough speech found to make clips.")
            st.stop()

        st.info("Step 3/3: Creating vertical videos...")
        progress = st.progress(0)
        created = []

        for i, item in enumerate(chosen):
            score, start, end, text = item
            clip = os.path.join(output, f"clip_{i+1}.mp4")
            srt = os.path.join(output, f"clip_{i+1}.srt")

            make_srt(segments, start, end, srt)

            cmd = [
                "ffmpeg", "-y",
                "-ss", str(start),
                "-i", source,
                "-t", str(end-start),
                "-vf",
                "scale=1080:1920:force_original_aspect_ratio=increase,"
                "crop=1080:1920,setsar=1,subtitles="
                + srt.replace("\\", "/"),
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-crf", "26",
                "-c:a", "aac",
                "-b:a", "128k",
                "-movflags", "+faststart",
                clip
            ]
            run(cmd)
            created.append((clip, srt, text))
            progress.progress((i+1)/len(chosen))

        st.success(f"Done! {len(created)} clips generated.")

        zip_path = os.path.join(work, "CLIP_AI.zip")
        with zipfile.ZipFile(zip_path, "w") as z:
            for clip, srt, text in created:
                z.write(clip, os.path.basename(clip))
                z.write(srt, os.path.basename(srt))

        for i, (clip, srt, text) in enumerate(created):
            st.markdown(f"### 🎥 Clip {i+1}")
            st.video(clip)
            with open(clip, "rb") as f:
                st.download_button(
                    f"⬇️ Download Clip {i+1}",
                    f.read(),
                    file_name=f"clip_{i+1}.mp4",
                    mime="video/mp4",
                    key=f"video_{i}"
                )
            st.caption(text[:400])

        with open(zip_path, "rb") as f:
            st.download_button(
                "📦 Download All Clips (ZIP)",
                f.read(),
                file_name="CLIP_AI.zip",
                mime="application/zip"
            )

    except Exception as e:
        st.error(f"Processing error: {e}")
