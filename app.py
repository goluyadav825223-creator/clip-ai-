
import streamlit as st
import tempfile
import subprocess
import zipfile
import re
from pathlib import Path
from faster_whisper import WhisperModel

st.set_page_config(page_title="CLIP AI", page_icon="🎬", layout="wide")

st.markdown("""
<style>
.stApp {background:#101010;color:white;}
h1,h2,h3 {color:#ff7900;}
.stButton>button {
    background:#ff7900;color:white;border:0;
    border-radius:10px;font-weight:bold;width:100%;
}
</style>
""", unsafe_allow_html=True)

st.title("🎬 CLIP AI")
st.caption("AI Podcast & Video Clip Maker")

st.info("अपनी या ऐसी वीडियो upload करो जिसे इस्तेमाल करने की तुम्हें अनुमति है।")

youtube_url = st.text_input(
    "YouTube video link (optional)",
    placeholder="https://www.youtube.com/watch?v=..."
)

st.caption("YouTube link अभी reference के लिए है। Clip बनाने के लिए नीचे video file upload करो।")

uploaded = st.file_uploader(
    "📁 Upload video",
    type=["mp4", "mov", "mkv", "webm"]
)

col1, col2 = st.columns(2)
with col1:
    clip_length = st.selectbox("Clip duration", [15, 20, 30, 45, 60], index=2)
with col2:
    clip_count = st.selectbox("Number of clips", [1, 2, 3, 4, 5], index=2)

@st.cache_resource
def load_model():
    return WhisperModel("tiny", device="cpu", compute_type="int8")

def run_command(command):
    result = subprocess.run(
        command, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-2500:])
    return result

def timestamp(seconds):
    ms = int(seconds * 1000)
    hours = ms // 3600000
    minutes = (ms % 3600000) // 60000
    secs = (ms % 60000) // 1000
    millis = ms % 1000
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"

def subtitle_escape(path):
    return str(path).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")

def make_srt(segments, start, end, output):
    lines = []
    index = 1
    for seg in segments:
        a = max(seg.start, start)
        b = min(seg.end, end)
        text = seg.text.strip()
        if b > a and text:
            lines.extend([
                str(index),
                f"{timestamp(a-start)} --> {timestamp(b-start)}",
                text,
                ""
            ])
            index += 1
    output.write_text("\n".join(lines), encoding="utf-8")

def choose_clips(segments, duration, length, count):
    candidates = []
    step = max(5, length // 3)
    for start in range(0, max(1, int(duration - length) + 1), step):
        end = min(duration, start + length)
        selected = [
            s for s in segments
            if s.end > start and s.start < end
        ]
        if not selected:
            continue
        words = " ".join(s.text.lower() for s in selected)
        keywords = [
            "लेकिन", "क्योंकि", "कैसे", "सच", "मतलब",
            "amazing", "secret", "important", "why",
            "how", "best", "never", "story", "लेकिन"
        ]
        bonus = sum(2 for word in keywords if word in words)
        speech = sum(max(0, min(s.end, end) - max(s.start, start)) for s in selected)
        score = speech + bonus
        candidates.append((score, start, end))

    candidates.sort(reverse=True)
    chosen = []
    for score, start, end in candidates:
        if all(end <= old_start or start >= old_end
               for _, old_start, old_end in chosen):
            chosen.append((score, start, end))
        if len(chosen) >= count:
            break
    return sorted(chosen, key=lambda x: x[1])

if st.button("🚀 GENERATE AI CLIPS", disabled=uploaded is None):
    if uploaded is None:
        st.warning("पहले video upload करो।")
        st.stop()

    try:
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            video_path = work / f"input{Path(uploaded.name).suffix.lower()}"
            video_path.write_bytes(uploaded.getbuffer())

            st.write("### 1. Video checking...")
            probe = run_command([
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(video_path)
            ])
            duration = float(probe.stdout.strip())

            if duration < clip_length:
                st.error("Video चुनी हुई clip duration से छोटी है।")
                st.stop()

            st.write("### 2. AI speech recognition...")
            progress = st.progress(10)
            model = load_model()
            segments_iter, info = model.transcribe(
                str(video_path),
                beam_size=1,
                vad_filter=True
            )
            segments = list(segments_iter)
            progress.progress(45)

            if not segments:
                st.error("इस video में साफ speech नहीं मिली।")
                st.stop()

            st.write("### 3. Finding interesting moments...")
            moments = choose_clips(
                segments, duration, clip_length, clip_count
            )

            if not moments:
                st.error("इस video से clips नहीं बन पाईं।")
                st.stop()

            output_dir = work / "clips"
            output_dir.mkdir()
            zip_path = work / "CLIP_AI_Clips.zip"

            for number, (score, start, end) in enumerate(moments, 1):
                st.write(f"Creating clip {number}/{len(moments)}...")
                srt_path = output_dir / f"clip_{number}.srt"
                mp4_path = output_dir / f"CLIP_AI_{number}.mp4"

                make_srt(segments, start, end, srt_path)

                subtitle_filter = subtitle_escape(srt_path)
                video_filter = (
                    "scale=1080:1920:force_original_aspect_ratio=increase,"
                    "crop=1080:1920,"
                    f"subtitles='{subtitle_filter}':"
                    "force_style='FontSize=18,PrimaryColour=&H00FFFFFF,"
                    "OutlineColour=&H00000000,BorderStyle=1,Outline=2,"
                    "Alignment=2,MarginV=100'"
                )

                run_command([
                    "ffmpeg", "-y",
                    "-ss", str(start),
                    "-i", str(video_path),
                    "-t", str(end - start),
                    "-vf", video_filter,
                    "-c:v", "libx264",
                    "-preset", "ultrafast",
                    "-crf", "25",
                    "-c:a", "aac",
                    "-b:a", "128k",
                    "-movflags", "+faststart",
                    str(mp4_path)
                ])

            progress.progress(90)
            with zipfile.ZipFile(zip_path, "w") as archive:
                for file in output_dir.glob("*.mp4"):
                    archive.write(file, arcname=file.name)

            progress.progress(100)
            st.success(f"🎉 {len(moments)} clips तैयार हैं!")

            for number, (score, start, end) in enumerate(moments, 1):
                file_path = output_dir / f"CLIP_AI_{number}.mp4"
                st.video(str(file_path))
                st.download_button(
                    f"⬇️ Download Clip {number}",
                    data=file_path.read_bytes(),
                    file_name=file_path.name,
                    mime="video/mp4",
                    key=f"download_{number}"
                )

            st.download_button(
                "📦 DOWNLOAD ALL CLIPS (ZIP)",
                data=zip_path.read_bytes(),
                file_name="CLIP_AI_Clips.zip",
                mime="application/zip"
            )

    except Exception as error:
        st.error("कुछ समस्या आई।")
        st.code(str(error))

st.divider()
st.caption("CLIP AI • AI-powered short video creator")
          
