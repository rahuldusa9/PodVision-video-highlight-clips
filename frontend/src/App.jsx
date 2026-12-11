import React, { useEffect, useState } from "react";

function fmtTime(sec) {
  const s = Math.max(0, Number(sec || 0));
  const m = Math.floor(s / 60);
  const rem = (s % 60).toFixed(1).padStart(4, "0");
  return `${m}:${rem}`;
}

function scoreColor(score) {
  if (score >= 0.7) return "#34d399";
  if (score >= 0.45) return "#fbbf24";
  return "#334155";
}

function ClipCard({ jobId, clip, onUpdated }) {
  const [startSec, setStartSec] = useState(clip.start_sec);
  const [endSec, setEndSec] = useState(clip.end_sec);
  const [aspectRatio, setAspectRatio] = useState(clip.aspect_ratio || "9:16");
  const [reframingMode, setReframingMode] = useState(clip.reframing_mode || "smart_face");
  const [subPos, setSubPos] = useState("bottom");
  const [fontSize, setFontSize] = useState(58);
  const [burnSubs, setBurnSubs] = useState(true);
  const [saving, setSaving] = useState(false);
  const [version, setVersion] = useState(0);
  const [err, setErr] = useState("");
  const [showPreview, setShowPreview] = useState(false);
  const [previewT, setPreviewT] = useState(() => 0.5 * (Number(clip.start_sec || 0) + Number(clip.end_sec || 0)));
  const [previewData, setPreviewData] = useState(null);
  const [previewLoading, setPreviewLoading] = useState(false);

  useEffect(() => {
    setStartSec(clip.start_sec);
    setEndSec(clip.end_sec);
    setPreviewT(0.5 * (Number(clip.start_sec || 0) + Number(clip.end_sec || 0)));
  }, [clip.start_sec, clip.end_sec]);

  async function loadCropPreview(targetT = previewT) {
    setPreviewLoading(true);
    setErr("");
    try {
      const qs = new URLSearchParams({
        t: String(targetT),
        aspect_ratio: aspectRatio,
        reframing_mode: reframingMode,
        start_sec: String(startSec),
        end_sec: String(endSec),
      });
      const r = await fetch(`/api/jobs/${jobId}/clips/${clip.rank}/preview?${qs.toString()}`);
      if (!r.ok) {
        const d = await r.json().catch(() => ({}));
        throw new Error(d.detail || "Preview failed");
      }
      setPreviewData(await r.json());
    } catch (ex) {
      setErr(ex.message);
    } finally {
      setPreviewLoading(false);
    }
  }

  async function handleRerender(e) {
    e.preventDefault();
    setSaving(true);
    setErr("");
    try {
      const resp = await fetch(`/api/jobs/${jobId}/clips/${clip.rank}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          start_sec: Number(startSec),
          end_sec: Number(endSec),
          aspect_ratio: aspectRatio,
          reframing_mode: reframingMode,
          burn_subtitles: burnSubs,
          subtitle_style: {
            position: subPos,
            font_size: Number(fontSize),
          },
        }),
      });
      if (!resp.ok) {
        const d = await resp.json().catch(() => ({}));
        throw new Error(d.detail || "Re-render failed");
      }
      const updated = await resp.json();
      setVersion((v) => v + 1);
      onUpdated(updated);
    } catch (ex) {
      setErr(ex.message);
    } finally {
      setSaving(false);
    }
  }

  const videoUrl = `/api/jobs/${jobId}/clips/${clip.rank}/video?v=${version}`;
  const srtUrl = `/api/jobs/${jobId}/clips/${clip.rank}/subtitles`;

  return (
    <div className="clip-card">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <strong>{clip.llm_analysis?.suggested_title || `Clip #${clip.rank}`}</strong>
        <div className="row">
          <span className="badge green">
            Final {(Number(clip.highlight_score || 0) * 100).toFixed(1)}%
          </span>
          {clip.llm_score != null && (
            <span className="badge">LLM {(Number(clip.llm_score) * 100).toFixed(0)}%</span>
          )}
          {clip.ml_score != null && (
            <span className="badge">ML {(Number(clip.ml_score) * 100).toFixed(1)}%</span>
          )}
          <span className="badge">{clip.language || "en"}</span>
          {clip.is_code_switched && <span className="badge amber">Code-Switched</span>}
        </div>
      </div>

      {clip.llm_analysis && (
        <div style={{ margin: "8px 0", padding: "8px 10px", borderRadius: 8, background: "#0b0f17", border: "1px solid #263248", fontSize: "0.8rem" }}>
          <div className="row" style={{ justifyContent: "space-between", marginBottom: 4 }}>
            <span className="badge amber">{clip.llm_analysis.category}</span>
            <small style={{ color: "#93a4be" }}>Topic: {clip.llm_analysis.topic}</small>
          </div>
          {clip.llm_analysis.opening_hook && (
            <div style={{ color: "#e6edf7", marginBottom: 3 }}>
              <strong>Hook:</strong> &ldquo;{clip.llm_analysis.opening_hook}&rdquo;
            </div>
          )}
          <div style={{ color: "#93a4be" }}>{clip.llm_analysis.context_summary}</div>
        </div>
      )}

      <p style={{ fontSize: "0.82rem", color: "#93a4be", margin: "8px 0" }}>
        Clip #{clip.rank} • {fmtTime(clip.start_sec)} – {fmtTime(clip.end_sec)} ({clip.duration_sec}s) •{" "}
        {clip.speaker_id || "SPEAKER_00"} • {clip.explanation}
      </p>
      {Array.isArray(clip.boundary_adjustments) && clip.boundary_adjustments.length > 0 && (
        <div className="row" style={{ marginBottom: 8, flexWrap: "wrap", gap: 4 }}>
          {clip.boundary_adjustments.map((adj) => (
            <span key={adj} className="badge" style={{ fontSize: "0.7rem" }}>
              {adj.replaceAll("_", " ")}
            </span>
          ))}
        </div>
      )}

      <video className="clip-video" controls preload="metadata" src={videoUrl} />

      <form onSubmit={handleRerender}>
        <div className="row">
          <div style={{ flex: 1 }}>
            <label>Start (sec)</label>
            <input
              type="number"
              step="0.1"
              value={startSec}
              onChange={(e) => setStartSec(e.target.value)}
            />
          </div>
          <div style={{ flex: 1 }}>
            <label>End (sec)</label>
            <input
              type="number"
              step="0.1"
              value={endSec}
              onChange={(e) => setEndSec(e.target.value)}
            />
          </div>
        </div>

        <div className="row">
          <div style={{ flex: 1 }}>
            <label>Aspect Ratio</label>
            <select value={aspectRatio} onChange={(e) => setAspectRatio(e.target.value)}>
              <option value="9:16">9:16 Vertical</option>
              <option value="1:1">1:1 Square</option>
              <option value="16:9">16:9 Landscape</option>
            </select>
          </div>
          <div style={{ flex: 1 }}>
            <label>Reframing Mode</label>
            <select value={reframingMode} onChange={(e) => setReframingMode(e.target.value)}>
              <option value="smart_face">Smart Face Tracking</option>
              <option value="active_speaker">Active Speaker</option>
              <option value="group">Group Framing</option>
              <option value="center">Centre Crop</option>
            </select>
          </div>
        </div>

        <div className="row">
          <div style={{ flex: 1 }}>
            <label>Subtitle Position</label>
            <select value={subPos} onChange={(e) => setSubPos(e.target.value)}>
              <option value="bottom">Bottom</option>
              <option value="middle">Middle</option>
              <option value="top">Top</option>
            </select>
          </div>
          <div style={{ width: 90 }}>
            <label>Font px</label>
            <input
              type="number"
              min="28"
              max="96"
              value={fontSize}
              onChange={(e) => setFontSize(e.target.value)}
            />
          </div>
        </div>

        <div style={{ marginBottom: 10 }}>
          <button
            type="button"
            className="btn secondary"
            style={{ width: "100%", fontSize: "0.78rem" }}
            onClick={() => {
              const next = !showPreview;
              setShowPreview(next);
              if (next) loadCropPreview(previewT);
            }}
          >
            {showPreview ? "Hide Face Tracking & Crop Preview" : "Inspect Face Tracking & Crop Preview"}
          </button>
          {showPreview && (
            <div style={{ marginTop: 10, padding: 10, borderRadius: 8, background: "#0b0f17", border: "1px solid #263248" }}>
              <div className="row" style={{ justifyContent: "space-between", marginBottom: 6 }}>
                <small style={{ color: "#93a4be" }}>Scrub Timestamp: {fmtTime(previewT)}</small>
                <button
                  type="button"
                  className="btn secondary"
                  style={{ padding: "3px 8px", fontSize: "0.72rem" }}
                  disabled={previewLoading}
                  onClick={() => loadCropPreview(previewT)}
                >
                  {previewLoading ? "Analyzing..." : "Refresh Frame"}
                </button>
              </div>
              <input
                type="range"
                min={Number(startSec)}
                max={Number(endSec)}
                step="0.5"
                value={previewT}
                onChange={(e) => setPreviewT(Number(e.target.value))}
                onMouseUp={() => loadCropPreview(previewT)}
                onTouchEnd={() => loadCropPreview(previewT)}
              />
              {previewData && (
                <div>
                  <div className="row" style={{ marginBottom: 8, gap: 6 }}>
                    <span className="badge green">Mode: {previewData.mode_used}</span>
                    <span className="badge">Faces: {previewData.faces?.length || 0}</span>
                    <span className="badge">
                      Crop: [{previewData.crop?.x},{previewData.crop?.y} {previewData.crop?.width}x{previewData.crop?.height}]
                    </span>
                    <span className="badge">Keyframes: {previewData.trajectory?.length || 0}</span>
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "1.4fr 0.8fr", gap: 8, alignItems: "start" }}>
                    <div>
                      <small style={{ color: "#93a4be", display: "block", marginBottom: 4 }}>Source + Faces + Crop Box</small>
                      <img
                        src={`data:image/jpeg;base64,${previewData.horizontal_jpeg_b64}`}
                        alt="Annotated horizontal frame"
                        style={{ width: "100%", borderRadius: 6, border: "1px solid #263248" }}
                      />
                    </div>
                    <div>
                      <small style={{ color: "#93a4be", display: "block", marginBottom: 4 }}>Dynamic Output</small>
                      <img
                        src={`data:image/jpeg;base64,${previewData.vertical_jpeg_b64}`}
                        alt="Reframed output preview"
                        style={{ width: "100%", borderRadius: 6, border: "1px solid #263248" }}
                      />
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        <label className="row" style={{ marginBottom: 10 }}>
          <input
            type="checkbox"
            checked={burnSubs}
            onChange={(e) => setBurnSubs(e.target.checked)}
            style={{ width: "auto", margin: 0 }}
          />
          <span>Burn original-language subtitles</span>
        </label>

        {err && <p style={{ color: "#fb7185", fontSize: "0.8rem" }}>{err}</p>}

        <div className="row">
          <button type="submit" className="btn" disabled={saving}>
            {saving ? "Rendering..." : "Update & Re-render"}
          </button>
          <a className="btn secondary" href={videoUrl} download={`clip_${clip.rank}.mp4`}>
            Download MP4
          </a>
          <a className="btn secondary" href={srtUrl} download={`clip_${clip.rank}.srt`}>
            Download SRT
          </a>
        </div>
      </form>
    </div>
  );
}

const PIPELINE_STAGES = [
  { label: "1. FFmpeg Audio", minPct: 10 },
  { label: "2. Multilingual ASR", minPct: 22 },
  { label: "3. Speaker Diarization", minPct: 54 },
  { label: "4. ML + HuBERT Scoring", minPct: 64 },
  { label: "5. Local LLM Analysis", minPct: 78 },
  { label: "6. Context Refiner", minPct: 83 },
  { label: "7. OpenCV + Render", minPct: 86 },
];

export default function App() {
  const [tab, setTab] = useState("workspace");
  const [health, setHealth] = useState(null);
  const [llmStatus, setLlmStatus] = useState(null);
  const [jobs, setJobs] = useState([]);
  const [activeJobId, setActiveJobId] = useState("");
  const [pollNonce, setPollNonce] = useState(0);
  const [activeJob, setActiveJob] = useState(null);
  const [transcript, setTranscript] = useState([]);
  const [timeline, setTimeline] = useState([]);
  const [clips, setClips] = useState([]);
  const [selectedSeg, setSelectedSeg] = useState(null);
  const [research, setResearch] = useState(null);

  // Upload & LLM/Reframing controls
  const [file, setFile] = useState(null);
  const [topK, setTopK] = useState(5);
  const [minClipSec, setMinClipSec] = useState(15);
  const [maxClipSec, setMaxClipSec] = useState(60);
  const [aspectRatio, setAspectRatio] = useState("9:16");
  const [reframingMode, setReframingMode] = useState("smart_face");
  const [useLlm, setUseLlm] = useState(true);
  const [llmModel, setLlmModel] = useState("qwen2.5:3b-instruct");
  const [highlightCategory, setHighlightCategory] = useState("general");
  const [langHint, setLangHint] = useState("");
  const [subPos, setSubPos] = useState("bottom");
  const [burnSubs, setBurnSubs] = useState(true);
  const [uploading, setUploading] = useState(false);

  async function refreshJobs() {
    const [hRes, jRes, lRes] = await Promise.all([fetch("/api/health"), fetch("/api/jobs"), fetch("/api/llm/status")]);
    if (hRes.ok) setHealth(await hRes.json());
    if (lRes.ok) {
      const lst = await lRes.json();
      setLlmStatus(lst);
      if (lst.active_model) {
        setLlmModel((prev) => prev || lst.active_model);
      }
    }
    if (jRes.ok) {
      const list = await jRes.json();
      setJobs(list);
      if (!activeJobId && list.length > 0) {
        setActiveJobId(list[0].job_id);
      }
    }
  }

  useEffect(() => {
    refreshJobs();
    fetch("/api/research/metrics")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => setResearch(d))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!activeJobId) return;
    let cancelled = false;
    let timer = null;

    setTranscript([]);
    setTimeline([]);
    setClips([]);
    setSelectedSeg(null);

    async function loadJobDetail() {
      const res = await fetch(`/api/jobs/${activeJobId}`);
      if (!res.ok || cancelled) return;
      const job = await res.json();
      if (cancelled) return;
      setActiveJob(job);
      setJobs((prev) => prev.map((j) => (j.job_id === job.job_id ? { ...j, ...job } : j)));

      if (job.status === "completed") {
        const [tRes, tlRes, cRes] = await Promise.all([
          fetch(`/api/jobs/${activeJobId}/transcript`),
          fetch(`/api/jobs/${activeJobId}/timeline`),
          fetch(`/api/jobs/${activeJobId}/clips`),
        ]);
        if (cancelled) return;
        if (tRes.ok) setTranscript(await tRes.json());
        if (tlRes.ok) setTimeline(await tlRes.json());
        if (cRes.ok) setClips(await cRes.json());
        if (timer) clearInterval(timer);
      } else if (job.status === "failed" && timer) {
        clearInterval(timer);
      }
    }

    loadJobDetail();
    timer = setInterval(loadJobDetail, 1200);
    return () => {
      cancelled = true;
      if (timer) clearInterval(timer);
    };
  }, [activeJobId, pollNonce]);

  async function handleUpload(e) {
    e.preventDefault();
    if (!file) return;
    setUploading(true);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("top_k", String(topK));
      fd.append("min_clip_sec", String(minClipSec));
      fd.append("max_clip_sec", String(maxClipSec));
      fd.append("aspect_ratio", aspectRatio);
      fd.append("reframing_mode", reframingMode);
      fd.append("use_llm", String(useLlm));
      fd.append("llm_model", llmModel);
      fd.append("highlight_category", highlightCategory);
      fd.append("language_hint", langHint);
      fd.append("subtitle_position", subPos);
      fd.append("burn_subtitles", String(burnSubs));

      const resp = await fetch("/api/jobs/upload", { method: "POST", body: fd });
      if (resp.ok) {
        const created = await resp.json();
        setActiveJobId(created.job_id);
        await refreshJobs();
      }
    } finally {
      setUploading(false);
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>Podcast Intelligence &amp; Auto-Clipping Engine</h1>
          <p>
            Trained Multimodal Highlight ML • Multilingual ASR (EN / HI / TE / Code-Switch) • FFmpeg + OpenCV 9:16
          </p>
        </div>
        <div className="row">
          {health && (
            <span className={`badge ${health.mongodb_connected ? "green" : "amber"}`}>
              {health.mongodb_connected ? "MongoDB Connected" : "Memory Store"} ({health.device})
            </span>
          )}
          {llmStatus && (
            <span className={`badge ${llmStatus.available && llmStatus.active_model ? "green" : "amber"}`}>
              {llmStatus.available && llmStatus.active_model
                ? `Ollama LLM: ${llmStatus.active_model}`
                : "Ollama Offline (ML Fallback)"}
            </span>
          )}
          <div className="tabs">
            <button
              className={`tab-btn ${tab === "workspace" ? "active" : ""}`}
              onClick={() => setTab("workspace")}
            >
              Studio Workspace
            </button>
            <button
              className={`tab-btn ${tab === "research" ? "active" : ""}`}
              onClick={() => setTab("research")}
            >
              ML Research &amp; Metrics
            </button>
          </div>
        </div>
      </header>

      {tab === "workspace" ? (
        <div className="grid-2">
          <aside>
            <div className="card">
              <h2>Upload Podcast Video / Audio</h2>
              <form onSubmit={handleUpload}>
                <label>Podcast File (.mp4, .mkv, .mp3, .wav)</label>
                <input type="file" accept="video/*,audio/*" onChange={(e) => setFile(e.target.files?.[0] || null)} />

                <div className="row">
                  <div style={{ flex: 1 }}>
                    <label>Top K Clips</label>
                    <input type="number" min="1" max="15" value={topK} onChange={(e) => setTopK(e.target.value)} />
                  </div>
                  <div style={{ flex: 1 }}>
                    <label>Min Sec</label>
                    <input type="number" min="5" max="90" value={minClipSec} onChange={(e) => setMinClipSec(e.target.value)} />
                  </div>
                  <div style={{ flex: 1 }}>
                    <label>Max Sec</label>
                    <input type="number" min="15" max="180" value={maxClipSec} onChange={(e) => setMaxClipSec(e.target.value)} />
                  </div>
                </div>

                <label className="row" style={{ marginBottom: 8 }}>
                  <input
                    type="checkbox"
                    checked={useLlm}
                    onChange={(e) => setUseLlm(e.target.checked)}
                    style={{ width: "auto", margin: 0 }}
                  />
                  <span>Use Local Ollama LLM for Contextual Highlights</span>
                </label>

                {useLlm && (
                  <>
                    <label>Local LLM Model</label>
                    <select value={llmModel} onChange={(e) => setLlmModel(e.target.value)}>
                      {(llmStatus?.installed_models?.length
                        ? Array.from(new Set(["qwen2.5:3b-instruct", ...llmStatus.installed_models]))
                        : ["qwen2.5:3b-instruct", "llama3.1:latest", "deepseek-r1:1.5b"]
                      ).map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                    </select>

                    <label>Highlight Category</label>
                    <select value={highlightCategory} onChange={(e) => setHighlightCategory(e.target.value)}>
                      <option value="general">General Highlights</option>
                      <option value="funny">Funny Clips</option>
                      <option value="educational">Educational Clips</option>
                      <option value="emotional">Emotional Clips</option>
                      <option value="motivational">Motivational Clips</option>
                      <option value="storytelling">Storytelling Clips</option>
                    </select>
                  </>
                )}

                <label>Output Format</label>
                <select value={aspectRatio} onChange={(e) => setAspectRatio(e.target.value)}>
                  <option value="9:16">9:16 Vertical (Shorts / Reels)</option>
                  <option value="1:1">1:1 Square</option>
                  <option value="16:9">16:9 Landscape</option>
                </select>

                <label>Reframing Mode (OpenCV YuNet + CSRT)</label>
                <select value={reframingMode} onChange={(e) => setReframingMode(e.target.value)}>
                  <option value="smart_face">Smart Face Tracking</option>
                  <option value="active_speaker">Active Speaker Framing</option>
                  <option value="group">Group Framing</option>
                  <option value="center">Centre Crop</option>
                </select>

                <label>Language Hint (optional, preserves original script)</label>
                <select value={langHint} onChange={(e) => setLangHint(e.target.value)}>
                  <option value="">Auto-detect (EN / HI / TE / Mixed)</option>
                  <option value="en">English (en)</option>
                  <option value="hi">Hindi (hi)</option>
                  <option value="te">Telugu (te)</option>
                </select>

                <label>Subtitle Position</label>
                <select value={subPos} onChange={(e) => setSubPos(e.target.value)}>
                  <option value="bottom">Bottom</option>
                  <option value="middle">Middle</option>
                  <option value="top">Top</option>
                </select>

                <label className="row" style={{ marginBottom: 12 }}>
                  <input
                    type="checkbox"
                    checked={burnSubs}
                    onChange={(e) => setBurnSubs(e.target.checked)}
                    style={{ width: "auto", margin: 0 }}
                  />
                  <span>Burn original-language subtitles</span>
                </label>

                <button type="submit" className="btn" style={{ width: "100%" }} disabled={!file || uploading}>
                  {uploading ? "Uploading..." : "Extract Highlights & Generate Clips"}
                </button>
              </form>
            </div>

            <div className="card">
              <h3>Recent Jobs</h3>
              {jobs.length === 0 ? (
                <p style={{ color: "#93a4be", fontSize: "0.85rem" }}>No jobs yet. Upload a podcast to begin.</p>
              ) : (
                jobs.map((j) => (
                  <div
                    key={j.job_id}
                    onClick={() => setActiveJobId(j.job_id)}
                    style={{
                      padding: "8px 10px",
                      borderRadius: 8,
                      marginBottom: 6,
                      cursor: "pointer",
                      background: j.job_id === activeJobId ? "#1e293b" : "transparent",
                      border: "1px solid #263248",
                    }}
                  >
                    <div className="row" style={{ justifyContent: "space-between" }}>
                      <strong style={{ fontSize: "0.85rem" }}>{j.filename}</strong>
                      <span className={`badge ${j.status === "completed" ? "green" : j.status === "failed" ? "rose" : "amber"}`}>
                        {j.status}
                      </span>
                    </div>
                  </div>
                ))
              )}
            </div>
          </aside>

          <main>
            {activeJob ? (
              <>
                <div className="card">
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <h2>{activeJob.filename}</h2>
                    <div className="row">
                      {activeJob.detected_language && <span className="badge">Lang: {activeJob.detected_language}</span>}
                      {activeJob.num_speakers != null && <span className="badge">Speakers: {activeJob.num_speakers}</span>}
                      {activeJob.llm_status && (
                        <span className={`badge ${activeJob.llm_status.llm_used ? "green" : "amber"}`}>
                          {activeJob.llm_status.llm_used
                            ? `LLM: ${activeJob.llm_status.model_used} (${activeJob.llm_status.category})`
                            : "ML Fallback Only"}
                        </span>
                      )}
                      {activeJob.processing_seconds != null && <span className="badge">{activeJob.processing_seconds}s</span>}
                      <button
                        type="button"
                        className="btn secondary"
                        style={{ padding: "4px 10px", fontSize: "0.75rem" }}
                        disabled={activeJob.status === "processing" || activeJob.status === "queued"}
                        onClick={async () => {
                          setClips([]);
                          setTimeline([]);
                          setTranscript([]);
                          setSelectedSeg(null);
                          await fetch(`/api/jobs/${activeJob.job_id}/reprocess`, {
                            method: "POST",
                            headers: { "Content-Type": "application/json" },
                            body: JSON.stringify({
                              use_llm: useLlm,
                              llm_model: llmModel,
                              highlight_category: highlightCategory,
                              top_k: Number(topK),
                              min_clip_sec: Number(minClipSec),
                              max_clip_sec: Number(maxClipSec),
                              reframing_mode: reframingMode,
                              aspect_ratio: aspectRatio,
                              language_hint: langHint || null,
                            }),
                          });
                          setPollNonce((n) => n + 1);
                        }}
                      >
                        Re-run ({highlightCategory})
                      </button>
                    </div>
                  </div>
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${activeJob.progress_pct || 0}%` }} />
                  </div>
                  <div className="row" style={{ justifyContent: "space-between", marginBottom: 8 }}>
                    <small style={{ color: "#93a4be" }}>
                      <strong>{activeJob.status.toUpperCase()}</strong> — {activeJob.stage_message} ({activeJob.progress_pct || 0}%)
                      {activeJob.error ? ` — Error: ${activeJob.error}` : ""}
                    </small>
                  </div>
                  <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                    {PIPELINE_STAGES.map((st, idx) => {
                      const pct = Number(activeJob.progress_pct || 0);
                      const nextMin = PIPELINE_STAGES[idx + 1]?.minPct ?? 100;
                      const isDone = activeJob.status === "completed" || pct >= nextMin;
                      const isCurrent = !isDone && pct >= st.minPct && activeJob.status !== "failed";
                      const badgeCls = isDone ? "badge green" : isCurrent ? "badge amber" : "badge";
                      return (
                        <span key={st.label} className={badgeCls} style={{ fontSize: "0.72rem" }}>
                          {isDone ? "✓ " : isCurrent ? "● " : ""}
                          {st.label}
                        </span>
                      );
                    })}
                  </div>
                </div>

                {timeline.length > 0 && (
                  <div className="card">
                    <h3>Podcast Highlight Probability Timeline</h3>
                    <div className="timeline-bar">
                      {timeline.map((seg) => (
                        <button
                          key={seg.segment_idx}
                          className="timeline-seg"
                          title={`${fmtTime(seg.start)}–${fmtTime(seg.end)}: ${(Number(seg.highlight_score || 0) * 100).toFixed(1)}%`}
                          style={{
                            flex: Math.max(1, Number(seg.duration || 10)),
                            background: scoreColor(Number(seg.highlight_score || 0)),
                          }}
                          onClick={() => setSelectedSeg(seg)}
                        />
                      ))}
                    </div>
                    {selectedSeg && (
                      <div className="utterance" style={{ marginTop: 10 }}>
                        <div className="row" style={{ justifyContent: "space-between" }}>
                          <strong>
                            {fmtTime(selectedSeg.start)} – {fmtTime(selectedSeg.end)} ({selectedSeg.speaker_id})
                          </strong>
                          <span className="badge green">
                            Score {(Number(selectedSeg.highlight_score || 0) * 100).toFixed(1)}%
                          </span>
                        </div>
                        <p style={{ margin: "6px 0 4px", fontSize: "0.9rem" }}>{selectedSeg.text}</p>
                        <small style={{ color: "#93a4be" }}>Signals: {selectedSeg.explanation}</small>
                      </div>
                    )}
                  </div>
                )}

                {activeJob.status === "completed" && clips.length > 0 && (
                  <div className="card">
                    <h3>Ranked Highlight Clips</h3>
                    <div className="clip-grid">
                      {clips.map((c) => (
                        <ClipCard
                          key={`${activeJob.job_id}-${c.rank}-${activeJob.updated_at || "0"}`}
                          jobId={activeJob.job_id}
                          clip={c}
                          onUpdated={(upd) =>
                            setClips((prev) => prev.map((x) => (x.rank === upd.rank ? upd : x)))
                          }
                        />
                      ))}
                    </div>
                  </div>
                )}

                {transcript.length > 0 && (
                  <div className="card">
                    <h3>Multilingual Transcript &amp; Speaker Turns</h3>
                    <div className="transcript-list">
                      {transcript.map((u, idx) => (
                        <div key={idx} className="utterance">
                          <div className="row" style={{ justifyContent: "space-between" }}>
                            <span className="badge">{u.speaker_id || "SPEAKER_00"}</span>
                            <div className="row">
                              <span className="badge">{u.language}</span>
                              {u.is_code_switched && <span className="badge amber">{u.code_switch_type}</span>}
                              {u.is_suspect_hallucination && <span className="badge rose">Flagged ASR</span>}
                              <small style={{ color: "#93a4be" }}>
                                {fmtTime(u.start)} – {fmtTime(u.end)}
                              </small>
                            </div>
                          </div>
                          <p style={{ margin: "6px 0 0", fontSize: "0.9rem" }}>{u.text}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div className="card">
                <h2>Ready</h2>
                <p style={{ color: "#93a4be" }}>Upload a podcast video or audio file on the left to run the ML pipeline.</p>
              </div>
            )}
          </main>
        </div>
      ) : (
        <div>
          <div className="card">
            <h2>Highlight Model Comparison (Held-Out Test Set)</h2>
            {research?.highlight_experiments?.models ? (
              <table>
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>PR-AUC</th>
                    <th>F1</th>
                    <th>Precision@5</th>
                    <th>Recall@5</th>
                    <th>NDCG@5</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(research.highlight_experiments.models).map(([name, m]) => (
                    <tr key={name}>
                      <td><strong>{name}</strong></td>
                      <td>{m.pr_auc}</td>
                      <td>{m.f1}</td>
                      <td>{m.precision_at_5}</td>
                      <td>{m.recall_at_5}</td>
                      <td>{m.ndcg_at_5}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <p style={{ color: "#93a4be" }}>Run Stage 3 training pipeline to populate highlight experiment metrics.</p>
            )}
          </div>

          <div className="card">
            <h2>Modality Ablations &amp; Per-Language ASR Benchmark</h2>
            {research?.highlight_experiments?.ablations && (
              <table style={{ marginBottom: 16 }}>
                <thead>
                  <tr>
                    <th>Ablation</th>
                    <th>PR-AUC</th>
                    <th>F1</th>
                    <th>NDCG@5</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(research.highlight_experiments.ablations).map(([name, m]) => (
                    <tr key={name}>
                      <td>{name}</td>
                      <td>{m.pr_auc}</td>
                      <td>{m.f1}</td>
                      <td>{m.ndcg_at_5}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            {research?.asr_fleurs?.per_language && (
              <table>
                <thead>
                  <tr>
                    <th>FLEURS Language</th>
                    <th>WER</th>
                    <th>CER</th>
                    <th>CPU RTF</th>
                  </tr>
                </thead>
                <tbody>
                  {research.asr_fleurs.per_language.map((row) => (
                    <tr key={row.language}>
                      <td>{row.language} ({row.fleurs_config})</td>
                      <td>{row.wer}</td>
                      <td>{row.cer}</td>
                      <td>{row.rtf}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
