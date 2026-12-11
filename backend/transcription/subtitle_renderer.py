"""Unicode SRT/ASS subtitle writer and Noto Sans Telugu font configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ml.config import PROJECT_ROOT


def get_fonts_dir() -> Path | None:
    """Return local bundled fonts dir containing NotoSansTelugu.ttf when present."""
    fdir = PROJECT_ROOT / "artifacts" / "fonts"
    if fdir.exists() and any(fdir.glob("*.ttf")):
        return fdir
    return None


def default_telugu_compatible_font() -> str:
    """Prefer Noto Sans Telugu when bundled font file exists, else Nirmala UI / Arial."""
    fdir = get_fonts_dir()
    if fdir is not None and (fdir / "NotoSansTelugu.ttf").exists():
        return "Noto Sans Telugu"
    return "Nirmala UI"


@dataclass
class SubtitleStyle:
    """User-customizable subtitle styling for ASS/libass burn-in."""

    font_name: str = ""
    font_size: int = 58
    primary_color: str = "&H00FFFFFF"  # ASS ABGR white
    outline_color: str = "&H00000000"  # black outline
    back_color: str = "&H80000000"     # semi-transparent dark backdrop
    position: str = "bottom"           # bottom | middle | top
    max_words_per_cue: int = 7

    def resolved_font(self) -> str:
        return self.font_name.strip() or default_telugu_compatible_font()

    def alignment_code(self) -> int:
        if self.position == "top":
            return 8
        if self.position == "middle":
            return 5
        return 2

    def margin_v(self) -> int:
        if self.position == "top":
            return 140
        if self.position == "middle":
            return 0
        return 200


def _format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(ms_total, 3600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _format_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    hrs, rem = divmod(cs_total, 3600_000)
    mins, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hrs:d}:{mins:02d}:{secs:02d}.{cs:02d}"


def write_srt(cues: Sequence[dict[str, Any]], output_path: str | Path) -> Path:
    """Write UTF-8 SRT subtitle file preserving original scripts."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        lines.append(str(idx))
        lines.append(f"{_format_srt_time(float(cue['start']))} --> {_format_srt_time(float(cue['end']))}")
        lines.append(str(cue["text"]).strip())
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_ass(
    cues: Sequence[dict[str, Any]],
    output_path: str | Path,
    style: SubtitleStyle | None = None,
    play_res_x: int = 1080,
    play_res_y: int = 1920,
) -> Path:
    """Write styled UTF-8 ASS subtitle file with Telugu/Hindi shaping & safe margins."""
    st = style or SubtitleStyle()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    margin_lr = max(60, int(play_res_x * 0.06))
    header = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {play_res_x}",
        f"PlayResY: {play_res_y}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{st.resolved_font()},{st.font_size},{st.primary_color},&H000000FF,"
        f"{st.outline_color},{st.back_color},-1,0,0,0,100,100,0,0,1,4,1,"
        f"{st.alignment_code()},{margin_lr},{margin_lr},{st.margin_v()},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    events = []
    for cue in cues:
        s = _format_ass_time(float(cue["start"]))
        e = _format_ass_time(float(cue["end"]))
        txt = str(cue["text"]).replace("\n", "\\N")
        events.append(f"Dialogue: 0,{s},{e},Default,,0,0,0,,{txt}")

    path.write_text("\n".join(header + events) + "\n", encoding="utf-8")
    return path
