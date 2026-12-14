"""Simple Studio + Live Edit UI (v2.14.0) — Family Standard HTML/CSS/JS.

Governing UX rules:
  - Plain, warm family-friendly language across every visible screen, button, empty state, and error.
  - Zero technical jargon / banned words anywhere a user can see.
  - Simple 4-item left navigation: Videos · Record · Presenters & Voices · Settings.
  - Home opens directly on a grid of video cards (thumbnail, title, human duration, status, Continue).
  - New Video flow as 3 numbered steps: 1 Write it -> 2 Check it -> 3 Make it.
  - Live Edit panel opens on the same screen with HTML5 playback, dual trim handles, split, speed,
    volume, Reset, Undo, keyboard hints, and quiet "Saved ✓" autosave (no Save button).
  - Advanced controls live inside a clearly marked, closed-by-default <details> "Advanced" expander.
"""

from __future__ import annotations

SIMPLE_STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>CutForge Studio</title>
<style>
  :root {
    --bg: #f6f7fb;
    --surface: #ffffff;
    --surface-soft: #eef2f8;
    --ink: #162032;
    --muted: #52627a;
    --border: #d5deec;
    --primary: #1d5fd6;
    --primary-hover: #174eb4;
    --primary-ink: #ffffff;
    --secondary-bg: #eaf0fa;
    --secondary-ink: #163058;
    --danger: #c62828;
    --danger-bg: #fdecec;
    --ok: #1b7f4b;
    --ok-bg: #e7f7ee;
    --warn: #9a5b00;
    --warn-bg: #fff5e1;
    --radius: 14px;
    --shadow: 0 2px 10px rgba(22, 32, 50, 0.06);
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    font-size: 16px;
    line-height: 1.5;
    color: var(--ink);
    background: var(--bg);
  }
  .app-shell {
    display: grid;
    grid-template-columns: 240px 1fr;
    min-height: 100vh;
  }
  @media (max-width: 820px) {
    .app-shell { grid-template-columns: 1fr; }
    .sidebar { flex-direction: row; flex-wrap: wrap; border-right: none; border-bottom: 1px solid var(--border); }
  }
  .sidebar {
    background: var(--surface);
    border-right: 1px solid var(--border);
    padding: 22px 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .brand {
    font-size: 21px;
    font-weight: 800;
    color: var(--ink);
    padding: 6px 10px 14px;
    letter-spacing: -0.02em;
  }
  .brand small {
    display: block;
    font-size: 13px;
    font-weight: 500;
    color: var(--muted);
    margin-top: 2px;
  }
  .nav-btn {
    display: flex;
    align-items: center;
    gap: 10px;
    width: 100%;
    min-height: 46px;
    padding: 10px 14px;
    border-radius: 12px;
    border: 1px solid transparent;
    background: transparent;
    color: var(--ink);
    font-size: 16px;
    font-weight: 600;
    text-align: left;
    cursor: pointer;
  }
  .nav-btn:hover { background: var(--surface-soft); }
  .nav-btn.active {
    background: var(--primary);
    color: var(--primary-ink);
  }
  .main-pane {
    padding: 28px 32px 48px;
    max-width: 1120px;
    width: 100%;
  }
  .view-section { display: none; }
  .view-section.active { display: block; }
  .top-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    margin-bottom: 22px;
  }
  h1 { margin: 0; font-size: 28px; font-weight: 800; letter-spacing: -0.02em; }
  h2 { margin: 0 0 8px; font-size: 21px; font-weight: 700; }
  h3 { margin: 0 0 6px; font-size: 17px; font-weight: 700; }
  .lead { margin: 4px 0 0; color: var(--muted); font-size: 15px; }
  .actions-row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }

  /* Consistent button system: ONE primary, ONE secondary */
  .btn-primary, .btn-secondary, .btn-danger {
    min-height: 44px;
    padding: 10px 20px;
    border-radius: 12px;
    font-size: 16px;
    font-weight: 700;
    cursor: pointer;
    border: 1px solid transparent;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    text-decoration: none;
  }
  .btn-primary {
    background: var(--primary);
    color: var(--primary-ink);
  }
  .btn-primary:hover { background: var(--primary-hover); }
  .btn-primary:disabled { opacity: 0.5; cursor: not-allowed; }
  .btn-secondary {
    background: var(--secondary-bg);
    color: var(--secondary-ink);
    border-color: var(--border);
  }
  .btn-secondary:hover { background: #dde7f7; }
  .btn-danger {
    background: var(--danger-bg);
    color: var(--danger);
    border-color: #f3c4c4;
  }
  .btn-danger:hover { background: #fbdada; }
  .btn-compact { min-height: 40px; padding: 8px 14px; font-size: 15px; }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 20px;
    box-shadow: var(--shadow);
    margin-bottom: 18px;
  }
  .hidden { display: none !important; }

  /* Banners & quiet autosave indicator */
  .banner {
    padding: 12px 16px;
    border-radius: 12px;
    margin-bottom: 16px;
    font-size: 15px;
    font-weight: 600;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .banner.info { background: var(--secondary-bg); color: var(--secondary-ink); }
  .banner.ok { background: var(--ok-bg); color: var(--ok); }
  .banner.error { background: var(--danger-bg); color: var(--danger); }
  .saved-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    border-radius: 999px;
    background: var(--ok-bg);
    color: var(--ok);
    font-weight: 700;
    font-size: 14px;
  }

  /* Video cards grid */
  .video-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
    gap: 18px;
  }
  .video-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
    box-shadow: var(--shadow);
    display: flex;
    flex-direction: column;
  }
  .video-thumb {
    width: 100%;
    aspect-ratio: 16 / 9;
    object-fit: cover;
    background: #1f2b3d;
    display: block;
  }
  .video-card-body {
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    flex: 1;
  }
  .video-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 14px;
    color: var(--muted);
  }
  .status-pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 700;
  }
  .status-Draft { background: var(--warn-bg); color: var(--warn); }
  .status-Ready { background: var(--secondary-bg); color: var(--secondary-ink); }
  .status-Done { background: var(--ok-bg); color: var(--ok); }

  .empty-state {
    background: var(--surface);
    border: 2px dashed var(--border);
    border-radius: var(--radius);
    padding: 44px 24px;
    text-align: center;
  }
  .empty-state p { color: var(--muted); font-size: 17px; margin: 0 0 20px; }

  /* 3-step bar */
  .step-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 20px;
  }
  .step-pill {
    flex: 1;
    min-width: 150px;
    padding: 12px 16px;
    border-radius: 12px;
    border: 1px solid var(--border);
    background: var(--surface);
    font-weight: 700;
    color: var(--muted);
    text-align: center;
  }
  .step-pill.active {
    background: var(--primary);
    color: var(--primary-ink);
    border-color: var(--primary);
  }
  .step-pill.done {
    background: var(--ok-bg);
    color: var(--ok);
    border-color: #b7e4ca;
  }

  /* Forms */
  .field { margin-bottom: 16px; }
  .field label { display: block; font-weight: 700; margin-bottom: 6px; font-size: 15px; }
  .field input[type="text"],
  .field input[type="password"],
  .field input[type="url"],
  .field select,
  .field textarea {
    width: 100%;
    min-height: 44px;
    padding: 10px 14px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: #ffffff;
    color: var(--ink);
    font-size: 16px;
    font-family: inherit;
  }
  .field textarea { min-height: 110px; resize: vertical; }
  .choice-row { display: flex; flex-wrap: wrap; gap: 10px; }
  .choice-chip {
    min-height: 44px;
    padding: 10px 16px;
    border-radius: 12px;
    border: 2px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    font-weight: 600;
    cursor: pointer;
  }
  .choice-chip.selected {
    border-color: var(--primary);
    background: var(--secondary-bg);
    color: var(--primary);
  }

  /* Scenes list & Live Edit Panel */
  .scene-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 14px 16px;
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--surface);
    margin-bottom: 10px;
  }
  .scene-row.editing { border-color: var(--primary); box-shadow: 0 0 0 2px rgba(29, 95, 214, 0.16); }
  .live-editor-box {
    border: 2px solid var(--primary);
    background: var(--surface);
    border-radius: var(--radius);
    padding: 20px;
    margin-bottom: 20px;
  }
  .live-video {
    width: 100%;
    max-height: 420px;
    border-radius: 12px;
    background: #101826;
    display: block;
    margin-bottom: 14px;
  }
  .timeline-wrap {
    position: relative;
    height: 52px;
    background: var(--surface-soft);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin: 12px 0 8px;
    user-select: none;
    touch-action: none;
  }
  .timeline-range {
    position: absolute;
    top: 8px;
    bottom: 8px;
    background: rgba(29, 95, 214, 0.22);
    border-top: 3px solid var(--primary);
    border-bottom: 3px solid var(--primary);
    border-radius: 6px;
  }
  .timeline-handle {
    position: absolute;
    top: 4px;
    bottom: 4px;
    width: 24px;
    min-height: 42px;
    transform: translateX(-50%);
    border-radius: 8px;
    background: var(--primary);
    color: #fff;
    border: 2px solid #ffffff;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.22);
    cursor: ew-resize;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 13px;
    touch-action: none;
  }
  .timeline-playhead {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 3px;
    background: var(--danger);
    pointer-events: none;
  }
  .trim-readout {
    font-weight: 700;
    font-size: 15px;
    color: var(--ink);
    margin: 6px 0 10px;
  }
  .kbd-hints {
    font-size: 13px;
    color: var(--muted);
    margin-top: 8px;
  }
  .kbd-hints kbd {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--surface-soft);
    font-family: inherit;
    font-weight: 700;
    color: var(--ink);
  }
  .sliders-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 16px;
    margin: 16px 0;
  }
  .slider-card {
    background: var(--surface-soft);
    border-radius: 12px;
    padding: 14px;
  }
  .slider-card input[type="range"] {
    width: 100%;
    height: 36px;
    accent-color: var(--primary);
    cursor: pointer;
  }

  /* Presenters & Voices photo cards */
  .photo-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(190px, 1fr));
    gap: 14px;
    margin-top: 12px;
  }
  .photo-card {
    background: var(--surface);
    border: 2px solid var(--border);
    border-radius: var(--radius);
    padding: 12px;
    text-align: center;
    cursor: pointer;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 8px;
  }
  .photo-card.selected {
    border-color: var(--primary);
    background: var(--secondary-bg);
  }
  .avatar-pic {
    width: 96px;
    height: 96px;
    border-radius: 50%;
    object-fit: cover;
    background: #dbe6f7;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 30px;
    font-weight: 800;
    color: var(--primary);
    overflow: hidden;
  }
  .avatar-pic img { width: 100%; height: 100%; object-fit: cover; }

  /* Progress bar */
  .progress-track {
    width: 100%;
    height: 14px;
    border-radius: 999px;
    background: var(--surface-soft);
    overflow: hidden;
    margin: 12px 0;
  }
  .progress-fill {
    height: 100%;
    width: 0%;
    background: var(--primary);
    transition: width 0.25s ease;
  }

  /* Record viewfinder */
  .viewfinder {
    width: 100%;
    max-height: 380px;
    border-radius: 14px;
    background: #101826;
    display: block;
    margin-bottom: 14px;
  }
  .mic-meter {
    height: 10px;
    border-radius: 999px;
    background: var(--surface-soft);
    overflow: hidden;
    margin-bottom: 14px;
  }
  .mic-fill { height: 100%; width: 0%; background: var(--ok); transition: width 0.08s linear; }

  /* Advanced expander (closed by default) */
  details.advanced-expander {
    margin-top: 18px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 18px;
  }
  details.advanced-expander > summary {
    cursor: pointer;
    font-weight: 700;
    color: var(--muted);
    min-height: 40px;
    display: flex;
    align-items: center;
  }
  .advanced-body { padding-top: 14px; }
  .keys-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
    gap: 12px;
    margin-top: 10px;
  }
  .key-card {
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
    background: var(--bg);
  }
  .undo-toast {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    padding: 8px 14px;
    border-radius: 10px;
    background: var(--warn-bg);
    color: var(--warn);
    font-weight: 600;
    font-size: 14px;
  }
  .btn-subtle-danger {
    background: var(--surface);
    color: var(--danger);
    border: 1px solid #fecaca;
    border-radius: 12px;
    padding: 0 16px;
    min-height: 44px;
    font-size: 15px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
  }
  .btn-subtle-danger:hover { background: var(--danger-bg); }
  .undo-slot-card {
    background: var(--warn-bg);
    border: 2px dashed #fcd34d;
    border-radius: var(--radius);
    padding: 20px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 12px;
    min-height: 220px;
  }
  .undo-slot-card p {
    margin: 0;
    font-size: 16px;
    font-weight: 600;
    color: var(--ink);
  }
  .deleted-link-row {
    display: flex;
    justify-content: flex-end;
    margin-top: 18px;
  }
  .overlay-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(15, 23, 42, 0.72);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
    z-index: 100;
  }
  .overlay-backdrop.hidden { display: none; }
  .overlay-card {
    background: var(--surface);
    border-radius: var(--radius);
    border: 1px solid var(--border);
    box-shadow: 0 18px 50px rgba(15, 23, 42, 0.35);
    width: 100%;
    max-width: 900px;
    padding: 22px;
  }
  .overlay-card.compact { max-width: 460px; }
</style>
</head>
<body>
<div class="app-shell">
  <nav class="sidebar" aria-label="Main navigation">
    <div class="brand">
      CutForge Studio
      <small>Simple Video Maker</small>
    </div>
    <button id="navVideos" class="nav-btn active" type="button">Videos</button>
    <button id="navRecord" class="nav-btn" type="button">Record</button>
    <button id="tabBankBtn" class="nav-btn" type="button">Presenters &amp; Voices</button>
    <button id="navSettings" class="nav-btn" type="button">Settings</button>
  </nav>

  <main class="main-pane">
    <div id="globalErrorBanner" class="banner error hidden" role="alert">
      <span id="globalErrorText"></span>
      <button id="dismissGlobalErrorBtn" class="btn-secondary btn-compact" type="button">Dismiss</button>
    </div>

    <!-- ===================== VIEW 1: VIDEOS (HOME + NEW VIDEO + LIVE EDIT) ===================== -->
    <section id="viewVideos" class="view-section active">
      <!-- Home grid -->
      <div id="videosHomePane">
        <div class="top-row">
          <div>
            <h1>Your Videos</h1>
            <p class="lead">Pick a video to continue, or start a fresh one.</p>
          </div>
          <div class="actions-row">
            <button id="startNewVideoBtn" class="btn-primary" type="button">Start a New Video</button>
            <button id="homeRecordBtn" class="btn-secondary" type="button">Record a Take</button>
          </div>
        </div>

        <div id="videosEmptyState" class="empty-state hidden">
          <p>Start by writing an idea or recording a quick video with your camera.</p>
          <div class="actions-row" style="justify-content:center;">
            <button id="emptyStartNewBtn" class="btn-primary" type="button">Start a New Video</button>
            <button id="emptyRecordBtn" class="btn-secondary" type="button">Record a Take</button>
          </div>
        </div>

        <div id="videosCardGrid" class="video-grid"></div>

        <div class="deleted-link-row">
          <button id="openRecentlyDeletedBtn" class="btn-secondary btn-compact" type="button">Recently Deleted</button>
        </div>
      </div>

      <!-- Recently Deleted view (reachable right from Videos screen) -->
      <div id="recentlyDeletedPane" class="hidden">
        <div class="top-row">
          <div>
            <h1>Recently Deleted</h1>
            <p class="lead">Videos you deleted stay here until you put them back or remove them forever.</p>
          </div>
          <button id="backFromDeletedBtn" class="btn-secondary" type="button">Back to Videos</button>
        </div>
        <div class="card">
          <div id="recentlyDeletedList"></div>
        </div>
      </div>

      <!-- New Video 3-Step Flow -->
      <div id="newVideoFlow" class="hidden">
        <div class="top-row">
          <div>
            <h1>Start a New Video</h1>
            <p class="lead">Follow three quick steps from idea to finished video.</p>
          </div>
          <button id="cancelNewVideoBtn" class="btn-secondary" type="button">Back to Videos</button>
        </div>

        <div id="newVideoStepBar" class="step-bar" aria-label="Video creation steps">
          <div id="stepPill1" class="step-pill active">1 Write it</div>
          <div id="stepPill2" class="step-pill">2 Check it</div>
          <div id="stepPill3" class="step-pill">3 Make it</div>
        </div>

        <!-- Step 1: Write it -->
        <div id="newVideoStep1" class="card">
          <h2>What is your video about?</h2>
          <div id="step1LocalStatus" class="banner info" style="margin-bottom:14px;">Checking your computer's writing helper…</div>
          <div class="field">
            <label for="newVideoTitle">Video title</label>
            <input id="newVideoTitle" type="text" placeholder="Example: Backyard Campfire Tips" />
          </div>
          <div class="field">
            <label for="newVideoIdea">Tell us what you want to say</label>
            <textarea id="newVideoIdea" placeholder="Write a few sentences about your topic, steps, or story..."></textarea>
          </div>
          <div class="field">
            <label id="videoStyleLabel">Video style</label>
            <div id="styleChoices" class="choice-row" role="group" aria-labelledby="videoStyleLabel">
              <button class="choice-chip selected" data-style="realistic" type="button">Realistic</button>
              <button class="choice-chip" data-style="animation" type="button">Animation</button>
            </div>
          </div>
          <div class="field">
            <label>How long should it be?</label>
            <div id="lengthChoices" class="choice-row">
              <button class="choice-chip selected" data-minutes="1" type="button">About 1 minute (Recommended)</button>
              <button class="choice-chip" data-minutes="3" type="button">About 3 minutes</button>
              <button class="choice-chip" data-minutes="10" type="button">About 10 minutes</button>
              <button class="choice-chip" data-minutes="20" type="button">About 20 minutes</button>
            </div>
          </div>

          <div class="field">
            <label>Pick who's on screen</label>
            <div id="step1PresenterCards" class="photo-grid"></div>
          </div>
          <div class="field">
            <label>Pick the voice</label>
            <div id="step1VoiceCards" class="photo-grid"></div>
          </div>

          <details id="studioAdvancedExpander" class="advanced-expander">
            <summary>Advanced</summary>
            <div class="advanced-body">
              <div id="studioTruthHeader" class="banner info">Prompt Studio &middot; Using Local AI (Recommended)</div>
              <div class="field">
                <label for="studioMinutes">Custom length (minutes)</label>
                <div class="actions-row">
                  <input id="studioMinutes" type="number" min="1" max="120" value="1" style="max-width:140px; min-height:44px; padding:8px 12px; border-radius:10px; border:1px solid var(--border);" />
                  <button id="long2HrBtn" class="btn-secondary btn-compact" data-mins="120" type="button">2 hours</button>
                </div>
              </div>
              <div class="field">
                <label for="studioWebcam">Include a recorded camera clip</label>
                <select id="studioWebcam">
                  <option value="">None (Recommended)</option>
                </select>
              </div>
              <div class="field">
                <label for="studioProvider">Writing helper</label>
                <select id="studioProvider">
                  <option value="ollama">Local AI — Ollama (Recommended)</option>
                  <option value="local">Local AI — Auto</option>
                  <option value="lmstudio">Local AI — LM Studio</option>
                  <option value="amd-cloud">AMD Cloud</option>
                  <option value="google-cloud">Google Cloud</option>
                  <option value="gemini">Gemini</option>
                  <option value="claude">Claude</option>
                  <option value="openai">ChatGPT</option>
                  <option value="muse">Muse</option>
                  <option value="mock">Offline Sample Draft</option>
                </select>
              </div>
              <div class="field">
                <label for="studioVisualGen">Picture helper</label>
                <select id="studioVisualGen">
                  <option value="local">Built-in Studio Cards (Recommended)</option>
                  <option value="comfyui">Local Pictures — ComfyUI</option>
                  <option value="gemini">Gemini Pictures</option>
                </select>
              </div>
            </div>
          </details>

          <div class="actions-row" style="margin-top:20px;">
            <button id="writeDraftBtn" class="btn-primary" type="button">Write Draft</button>
            <span id="step1StatusText" class="lead"></span>
          </div>
        </div>

        <!-- Step 2: Check it (existing approval gate in plain words) -->
        <div id="newVideoStep2" class="card hidden">
          <h2>Check your draft</h2>
          <p class="lead">Read through the scenes below. When everything looks right, tap the button to continue.</p>
          <div id="draftOutlineBox" class="card" style="background:var(--surface-soft); margin-top:14px;"></div>
          <div class="actions-row">
            <button id="approveDraftBtn" class="btn-primary" type="button">Looks Good — Continue</button>
            <button id="backToStep1Btn" class="btn-secondary" type="button">Edit My Idea</button>
          </div>
        </div>

        <!-- Step 3: Make it -->
        <div id="newVideoStep3" class="card hidden">
          <h2>Ready to make your video</h2>
          <p class="lead">Your draft is checked and ready. Tap below and we'll put your video together.</p>
          <div class="actions-row" style="margin-top:14px;">
            <button id="makeDraftVideoBtn" class="btn-primary" type="button">Make Video</button>
          </div>
          <div id="draftBuildProgress" class="hidden" style="margin-top:18px;">
            <div id="draftBuildStatusLine" style="font-weight:700;">Adding voices…</div>
            <div class="progress-track"><div id="draftBuildProgressFill" class="progress-fill"></div></div>
          </div>
          <div id="draftBuildFinished" class="hidden" style="margin-top:18px;">
            <div class="banner ok">Your video is ready!</div>
            <video id="draftFinishedPlayer" class="live-video hidden" controls></video>
            <div class="actions-row">
              <button id="draftPlayBtn" class="btn-primary" type="button">Play</button>
              <a id="draftDownloadLink" class="btn-secondary" href="#" download>Download</a>
              <button id="draftMakeAnotherBtn" class="btn-secondary" type="button">Make another</button>
            </div>
          </div>
        </div>
      </div>

      <!-- Active Video View + Live Edit Panel (same screen!) -->
      <div id="videoWorkspacePane" class="hidden">
        <div class="top-row">
          <div>
            <h1 id="activeVideoTitle">Video</h1>
            <p id="activeVideoSubtitle" class="lead"></p>
          </div>
          <div class="actions-row">
            <button id="makeVideoBtn" class="btn-primary" type="button">Make Video</button>
            <button id="playFinishedBtn" class="btn-secondary hidden" type="button">Play</button>
            <a id="downloadFinishedLink" class="btn-secondary hidden" href="#" download>Download</a>
            <button id="shareYoutubeBtn" class="btn-secondary hidden" type="button">Share to YouTube</button>
            <button id="backToVideosBtn" class="btn-secondary" type="button">Back to Videos</button>
          </div>
        </div>

        <!-- Finished video inline player -->
        <div id="finishedPreviewCard" class="card hidden">
          <div class="top-row" style="margin-bottom:10px;">
            <h3>Watch Your Video</h3>
            <button id="closeFinishedPreviewBtn" class="btn-secondary btn-compact" type="button">Close Player</button>
          </div>
          <video id="previewPlayer" controls class="live-video"></video>
        </div>

        <!-- Live build progress -->
        <div id="buildProgressCard" class="card hidden">
          <div id="buildProgressLine" style="font-weight:700;">Adding voices…</div>
          <div class="progress-track"><div id="buildProgressFill" class="progress-fill"></div></div>
          <div id="buildDoneActions" class="actions-row hidden" style="margin-top:12px;">
            <button id="buildDonePlayBtn" class="btn-primary" type="button">Play</button>
            <a id="buildDoneDownloadLink" class="btn-secondary" href="#" download>Download</a>
            <button id="buildDoneAnotherBtn" class="btn-secondary" type="button">Make another</button>
          </div>
        </div>

        <!-- LIVE TAKE EDITOR (same screen, non-destructive, autosaving) -->
        <div id="liveEditPanel" class="live-editor-box hidden" aria-label="Live Take Editor">
          <div class="top-row" style="margin-bottom:10px;">
            <div>
              <h2 id="liveEditHeading">Edit Clip</h2>
              <p class="lead">Your original recording is never changed. Every tweak saves automatically.</p>
            </div>
            <div class="actions-row">
              <span id="liveSavedBadge" class="saved-badge">Saved &#10003;</span>
              <button id="liveEditDoneBtn" class="btn-primary btn-compact" type="button">Done</button>
            </div>
          </div>

          <video id="liveEditVideo" class="live-video" controls></video>

          <div id="liveTimelineTrack" class="timeline-wrap" aria-label="Clip timeline">
            <div id="liveTrimRange" class="timeline-range" style="left:0%; width:100%;"></div>
            <div id="livePlayhead" class="timeline-playhead" style="left:0%;"></div>
            <button id="trimInHandle" class="timeline-handle" type="button" style="left:0%;" aria-label="Start handle">&#9664;</button>
            <button id="trimOutHandle" class="timeline-handle" type="button" style="left:100%;" aria-label="End handle">&#9654;</button>
          </div>

          <div id="liveTrimReadout" class="trim-readout">In 0:00.0 &middot; Out 0:00.0 &middot; Length 0:00.0</div>

          <div class="actions-row">
            <button id="setInPlayheadBtn" class="btn-secondary btn-compact" type="button">Set In at Playhead</button>
            <button id="setOutPlayheadBtn" class="btn-secondary btn-compact" type="button">Set Out at Playhead</button>
            <button id="splitPlayheadBtn" class="btn-secondary btn-compact" type="button">Split at Playhead</button>
            <button id="resetClipBtn" class="btn-secondary btn-compact" type="button">Reset</button>
            <span id="undoEditWrap" class="undo-toast hidden">
              <span>You can undo this</span>
              <button id="undoEditBtn" class="btn-secondary btn-compact" type="button">Undo</button>
            </span>
          </div>

          <div class="kbd-hints">
            Shortcuts: <kbd>Space</kbd> Play / Pause &middot; <kbd>[</kbd> Set In &middot; <kbd>]</kbd> Set Out &middot; <kbd>S</kbd> Split
          </div>

          <div class="sliders-grid">
            <div class="slider-card">
              <div class="top-row" style="margin-bottom:6px;">
                <strong>Speed</strong>
                <span id="liveSpeedReadout" style="font-weight:700;">100%</span>
              </div>
              <input id="liveSpeedSlider" type="range" min="50" max="200" step="5" value="100" aria-label="Playback speed" />
              <div class="actions-row" style="margin-top:6px;">
                <button class="btn-secondary btn-compact speed-quick" data-speed="90" type="button">90%</button>
                <button class="btn-secondary btn-compact speed-quick" data-speed="100" type="button">100%</button>
                <button class="btn-secondary btn-compact speed-quick" data-speed="110" type="button">110%</button>
              </div>
            </div>
            <div class="slider-card">
              <div class="top-row" style="margin-bottom:6px;">
                <strong>Volume</strong>
                <span id="liveVolumeReadout" style="font-weight:700;">100%</span>
              </div>
              <input id="liveVolumeSlider" type="range" min="0" max="150" step="5" value="100" aria-label="Clip volume" />
              <div class="lead" style="font-size:13px;">Slide above 100% to boost quiet speech when making the final video.</div>
            </div>
          </div>
        </div>

        <!-- Video style switch (change before making the video) -->
        <div class="card">
          <div class="field" style="margin-bottom:0;">
            <label id="workspaceStyleLabel">Video style</label>
            <div id="workspaceStyleChoices" class="choice-row" role="group" aria-labelledby="workspaceStyleLabel">
              <button class="choice-chip selected" data-style="realistic" type="button">Realistic</button>
              <button class="choice-chip" data-style="animation" type="button">Animation</button>
            </div>
            <p class="lead" style="margin-top:8px;">Pick how this video looks before you make it. Changing the style saves right away.</p>
          </div>
        </div>

        <!-- Scenes list -->
        <div class="card">
          <div class="top-row" style="margin-bottom:12px;">
            <div>
              <h2>Scenes</h2>
              <p class="lead">Tap Edit on any scene to trim, split, or adjust speed and volume.</p>
            </div>
            <button id="recordAnotherTakeBtn" class="btn-secondary btn-compact" type="button">Record a Take</button>
          </div>
          <div id="videoScenesList"></div>
        </div>

        <!-- YouTube Share drawer -->
        <div id="youtubeShareCard" class="card hidden">
          <div class="top-row" style="margin-bottom:10px;">
            <h2>Share to YouTube</h2>
            <button id="closeYoutubeBtn" class="btn-secondary btn-compact" type="button">Close</button>
          </div>
          <div id="ytDisconnectedBox" class="hidden">
            <p class="lead">Connect your YouTube channel once in Settings &rarr; Connections, then share finished videos right from here.</p>
          </div>
          <div id="ytFormBox" class="hidden">
            <div class="field">
              <label for="ytTitleInput">YouTube title</label>
              <input id="ytTitleInput" type="text" />
            </div>
            <div class="field">
              <label for="ytDescInput">Description</label>
              <textarea id="ytDescInput"></textarea>
            </div>
            <div class="field">
              <label for="ytPrivacySelect">Who can see it?</label>
              <select id="ytPrivacySelect">
                <option value="unlisted" selected>Unlisted — only people with the link (Recommended)</option>
                <option value="private">Private — only you</option>
                <option value="public">Public — everyone</option>
              </select>
            </div>
            <button id="ytConfirmUploadBtn" class="btn-primary" type="button">Share to YouTube Now</button>
            <div id="ytStatusLine" class="lead" style="margin-top:10px;"></div>
          </div>
        </div>
      </div>
    </section>

    <!-- ===================== VIEW 2: RECORD ===================== -->
    <section id="viewRecord" class="view-section">
      <div class="top-row">
        <div>
          <h1>Record a Take</h1>
          <p class="lead">Your camera and mic stay on this computer and footage never leaves it. When you stop, the clip opens straight in the editor.</p>
        </div>
      </div>

      <div class="card">
        <video id="livePreview" class="viewfinder" autoplay muted playsinline></video>
        <div class="mic-meter"><div id="micLevelFill" class="mic-fill"></div></div>
        <div class="sliders-grid">
          <div class="field">
            <label for="cameraSelect">Camera</label>
            <select id="cameraSelect"></select>
          </div>
          <div class="field">
            <label for="micSelect">Microphone</label>
            <select id="micSelect"></select>
          </div>
        </div>
        <div class="actions-row">
          <button id="recordBtn" class="btn-primary" type="button">Start Recording</button>
          <span id="recordTimerBadge" style="font-weight:700; font-size:18px;">00:00</span>
          <span id="recordStatusNote" class="lead"></span>
        </div>
      </div>
    </section>

    <!-- ===================== VIEW 3: PRESENTERS & VOICES ===================== -->
    <section id="viewPresenters" class="view-section">
      <div class="top-row">
        <div>
          <h1>Presenters &amp; Voices</h1>
          <p class="lead">Pick who appears on screen and listen to voices before choosing one.</p>
        </div>
        <div class="actions-row">
          <button id="addPersonBtn" class="btn-primary" type="button" aria-label="Add Avatar/Character">Add a Person</button>
          <button id="bankFromClipBtn" class="btn-secondary" type="button">Pull from a Video Clip</button>
        </div>
      </div>

      <div class="card">
        <h2>Pick who's on screen</h2>
        <div id="presenterPhotoGrid" class="photo-grid"></div>
      </div>

      <div class="card">
        <h2>Pick the voice</h2>
        <p class="lead">Tap Play on any card to hear a quick sample.</p>
        <div id="voiceCardGrid" class="photo-grid"></div>
        <audio id="voiceSampleAudio" class="hidden"></audio>
      </div>

      <!-- Friendly Add Person inline panel -->
      <div id="addPersonCard" class="card hidden">
        <div class="top-row">
          <h2>Add a Person</h2>
          <button id="closeAddPersonBtn" class="btn-secondary btn-compact" type="button">Close</button>
        </div>
        <div class="field">
          <label for="newPersonName">Name</label>
          <input id="newPersonName" type="text" placeholder="Example: Sarah" />
        </div>
        <div class="field">
          <label for="newPersonNotes">Notes (optional)</label>
          <input id="newPersonNotes" type="text" placeholder="Warm and friendly host" />
        </div>
        <div class="actions-row">
          <button id="createPersonBtn" class="btn-primary" type="button">Add Person</button>
          <span id="addPersonStatus" class="lead"></span>
        </div>
      </div>

      <!-- Friendly Pull from a Video Clip inline panel -->
      <div id="clipPullCard" class="card hidden">
        <div class="top-row">
          <h2>Pull from a Video Clip</h2>
          <button id="closeClipPullBtn" class="btn-secondary btn-compact" type="button">Close</button>
        </div>
        <p class="lead">Pick one short video clip of someone speaking — we'll pull their photo and voice sample right from it.</p>
        <div class="field">
          <label for="clipPullName">Person's name</label>
          <input id="clipPullName" type="text" placeholder="Example: Alex" />
        </div>
        <div class="field">
          <label for="clipPullFile">Choose a video file</label>
          <input id="clipPullFile" type="file" accept="video/*" />
        </div>
        <div class="actions-row">
          <button id="runClipPullBtn" class="btn-primary" type="button">Pull Photo &amp; Voice</button>
          <span id="clipPullStatus" class="lead"></span>
        </div>
      </div>
    </section>

    <!-- ===================== VIEW 4: SETTINGS ===================== -->
    <section id="settingsView" class="view-section">
      <div class="top-row">
        <div>
          <h1>Settings</h1>
          <p class="lead">Everything here saves automatically — no extra steps needed.</p>
        </div>
        <span id="settingsSavedBadge" class="saved-badge">Saved &#10003;</span>
      </div>

      <div id="settingsStatusBanner" class="banner info hidden"></div>

      <!-- Group 1: Your Videos -->
      <div class="card">
        <h2>Your Videos</h2>
        <p class="lead">Manage your saved videos or bring back a recently deleted one (you can undo deletions anytime).</p>
        <div id="projectsManageList" style="margin-top:12px;"></div>
        <h3 style="margin-top:16px;">Recently Deleted</h3>
        <div id="projectsTrashList" style="margin-top:8px;"></div>
      </div>

      <!-- Group 2: Presenters & Voices -->
      <div class="card">
        <h2>Presenters &amp; Voices</h2>
        <p class="lead">Keep a safe backup copy of your presenters and voices on this computer.</p>
        <div class="actions-row" style="margin-top:10px;">
          <a id="backupPeopleLink" class="btn-secondary" href="/api/bank/backup/export" download>Download Safe Backup</a>
        </div>
      </div>

      <!-- Group 3: Connections -->
      <div class="card">
        <h2>Connections</h2>
        <p class="lead">CutForge works right on this computer out of the box. Connect YouTube or extra helpers only if you want them.</p>
        <div id="connectionsSummaryLine" class="banner ok" style="margin-top:12px;">Ready on this computer (Recommended)</div>

        <details id="advancedSettingsExpander" class="advanced-expander">
          <summary>Advanced</summary>
          <div class="advanced-body">
            <div id="localAiSettingsCard" class="card" style="background:var(--bg);">
              <h3>Local AI Helpers</h3>
              <p class="lead">Run writing and picture helpers directly on this computer with no cloud account.</p>
              <div id="localAiStatusList" class="lead" style="margin-top:8px;">Checking local helpers…</div>
              <div class="field" style="margin-top:10px;">
                <label for="localModelInput">Local Qwen tag (optional — leave blank to auto-pick best Qwen)</label>
                <input id="localModelInput" name="local_model" type="text" placeholder="e.g. qwen3.5:9b" />
              </div>
              <div class="actions-row">
                <button id="testLocalModelBtn" class="btn-secondary btn-compact" type="button">Check Local Helper</button>
                <span id="localModelCheckResult" class="lead"></span>
              </div>
            </div>

            <div id="tailscaleSettingsCard" class="card" style="background:var(--bg);">
              <h3>Private Network Sharing (Tailscale)</h3>
              <p class="lead">Optional: let a trusted family member or helper open Studio over your private Tailscale network.</p>
              <label style="display:flex; align-items:center; gap:10px; min-height:42px; font-weight:600; cursor:pointer;">
                <input id="tsEnableCheck" type="checkbox" style="width:20px; height:20px;" />
                Allow access from my Tailscale network
              </label>
              <div id="tsStatusLine" class="lead" style="margin-top:6px;">Off (this computer only)</div>
            </div>

            <section class="adv-keys-section">
              <h3>Cloud Writing &amp; Picture Keys</h3>
              <p class="lead">Optional cloud keys are kept privately on this computer and never copied into your videos.</p>
              <div class="adv-keys-wrap">
                <div id="settingsKeysGrid" class="keys-grid"></div>
              </div>
            </section>
          </div>
        </details>
      </div>
    </section>
  </main>
</div>

<!-- Same-screen Video Play Overlay -->
<div id="homePlayOverlay" class="overlay-backdrop hidden" role="dialog" aria-modal="true" aria-labelledby="homePlayTitle">
  <div class="overlay-card">
    <div class="top-row" style="margin-bottom:14px;">
      <h2 id="homePlayTitle">Playing Video</h2>
      <button id="homePlayDoneBtn" class="btn-primary btn-compact" type="button">Done</button>
    </div>
    <video id="homePlayVideo" class="live-video" controls playsinline></video>
  </div>
</div>

<!-- Plain-language single-step Delete / Delete Forever confirmation overlay -->
<div id="cardConfirmOverlay" class="overlay-backdrop hidden" role="dialog" aria-modal="true" aria-labelledby="cardConfirmText">
  <div class="overlay-card compact">
    <h2 id="cardConfirmText" style="margin-bottom:18px;">Delete this video? You can undo this.</h2>
    <div class="actions-row" style="justify-content:flex-end;">
      <button id="cardConfirmKeepBtn" class="btn-secondary" type="button">Keep</button>
      <button id="cardConfirmActionBtn" class="btn-danger" type="button">Delete</button>
    </div>
  </div>
</div>

<script src="/static/ui-utils.js"></script>
<script>
"use strict";

const state = {
  activeView: "videos",
  videos: [],
  trashed: [],
  activeProjectPath: null,
  activeVideoTitle: "",
  scenes: [],
  editingSceneId: null,
  editingSourceDur: 0,
  trimIn: 0,
  trimOut: 0,
  speedPct: 100,
  volumePct: 100,
  draggingHandle: null,
  saveTimer: null,
  draftDir: null,
  selectedMinutes: 1,
  selectedStyle: "realistic",
  activeStyle: "realistic",
  selectedPresenterName: "",
  selectedVoiceLabel: "",
  recording: false,
  recordTimerId: null,
  recordSeconds: 0,
  previewStream: null,
  buildPollId: null,
  bankPairs: [],
  voiceCatalog: [],
  hasOutputs: false,
  studioConfig: null,
  recentDeletedSlots: [],
  pendingConfirmAction: null
};

function showFriendlyError(msg) {
  const banner = document.getElementById("globalErrorBanner");
  const txt = document.getElementById("globalErrorText");
  txt.textContent = msg || "Something didn't work — please try again.";
  banner.classList.remove("hidden");
}

function hideFriendlyError() {
  document.getElementById("globalErrorBanner").classList.add("hidden");
}

function markStyleChips(containerId, style) {
  const host = document.getElementById(containerId);
  if (!host) return;
  host.querySelectorAll(".choice-chip").forEach((c) => {
    c.classList.toggle("selected", c.getAttribute("data-style") === style);
  });
}

function bindStyleChips(containerId, fn) {
  const host = document.getElementById(containerId);
  if (!host) return;
  host.querySelectorAll(".choice-chip").forEach((chip) => {
    chip.addEventListener("click", () => fn(chip.getAttribute("data-style") || "realistic"));
  });
}

function fmtShortTime(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const mins = Math.floor(s / 60);
  const rem = (s - mins * 60).toFixed(1).padStart(4, "0");
  return mins + ":" + rem;
}

function flashSaved(badgeId) {
  const el = document.getElementById(badgeId || "liveSavedBadge");
  if (!el) return;
  el.textContent = "Saved \u2713";
  el.style.opacity = "1";
}

async function apiFetch(url, opts) {
  const res = await fetch(url, opts || {});
  let data = {};
  try { data = await res.json(); } catch (_) { data = {}; }
  if (!res.ok) {
    throw new Error(data.friendly_error || data.error || "That didn't work — please try again.");
  }
  return data;
}

function switchView(viewName) {
  state.activeView = viewName;
  hideFriendlyError();
  const map = {
    videos: ["viewVideos", "navVideos"],
    record: ["viewRecord", "navRecord"],
    presenters: ["viewPresenters", "tabBankBtn"],
    settings: ["settingsView", "navSettings"]
  };
  Object.keys(map).forEach((k) => {
    const pair = map[k];
    document.getElementById(pair[0]).classList.toggle("active", k === viewName);
    document.getElementById(pair[1]).classList.toggle("active", k === viewName);
  });
  if (viewName === "videos") { loadVideosHome(); }
  if (viewName === "record") { loadDevices(); startCameraPreview(); }
  if (viewName === "presenters") { loadBankView(); }
  if (viewName === "settings") { loadSettingsKeys(); refreshProjectsModal(); loadLocalAiStatus(); loadTailscaleStatus(); }
}

/* --------------------- HOME: VIDEO CARDS, DELETE/UNDO, RECENTLY DELETED & PLAY --------------------- */
async function loadVideosHome() {
  try {
    const data = await apiFetch("/api/videos");
    state.videos = data.videos || [];
    state.trashed = data.trashed || [];
    const activeTrashIds = new Set(state.trashed.map((t) => t.trash_id));
    state.recentDeletedSlots = state.recentDeletedSlots.filter((s) => activeTrashIds.has(s.trash_id));
    updateRecentlyDeletedButton();
    renderVideosGrid();
    if (!document.getElementById("recentlyDeletedPane").classList.contains("hidden")) {
      renderRecentlyDeletedList();
    }
  } catch (err) {
    showFriendlyError(err.message);
  }
}

function updateRecentlyDeletedButton() {
  const btn = document.getElementById("openRecentlyDeletedBtn");
  if (!btn) return;
  const n = state.trashed.length;
  btn.textContent = n > 0 ? ("Recently Deleted (" + n + ")") : "Recently Deleted";
}

function openCardConfirm(message, actionLabel, onConfirm) {
  document.getElementById("cardConfirmText").textContent = message;
  document.getElementById("cardConfirmActionBtn").textContent = actionLabel;
  state.pendingConfirmAction = onConfirm;
  document.getElementById("cardConfirmOverlay").classList.remove("hidden");
}

function closeCardConfirm() {
  state.pendingConfirmAction = null;
  document.getElementById("cardConfirmOverlay").classList.add("hidden");
}

function openHomePlayOverlay(title, playUrl) {
  const vid = document.getElementById("homePlayVideo");
  document.getElementById("homePlayTitle").textContent = title || "Playing Video";
  vid.src = playUrl;
  document.getElementById("homePlayOverlay").classList.remove("hidden");
  vid.play().catch(() => {});
}

function closeHomePlayOverlay() {
  const vid = document.getElementById("homePlayVideo");
  vid.pause();
  vid.removeAttribute("src");
  vid.load();
  document.getElementById("homePlayOverlay").classList.add("hidden");
}

async function performSoftDeleteVideo(videoPath, videoTitle, cardIndex) {
  closeHomePlayOverlay();
  try {
    const res = await apiFetch("/api/videos/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: videoPath, confirm: true })
    });
    const trashId = res.trashed && res.trashed.trash_id;
    state.videos = res.videos || [];
    state.trashed = res.trashed_videos || [];
    if (trashId) {
      state.recentDeletedSlots.push({ index: cardIndex, trash_id: trashId, title: videoTitle || "Video" });
    }
    if (state.activeProjectPath === videoPath) {
      state.activeProjectPath = null;
    }
    updateRecentlyDeletedButton();
    renderVideosGrid();
  } catch (err) {
    showFriendlyError(err.message);
  }
}

async function performRestoreVideo(trashId) {
  try {
    const res = await apiFetch("/api/videos/restore", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ trash_id: trashId })
    });
    state.recentDeletedSlots = state.recentDeletedSlots.filter((s) => s.trash_id !== trashId);
    state.videos = res.videos || [];
    state.trashed = res.trashed_videos || [];
    updateRecentlyDeletedButton();
    renderVideosGrid();
    if (!document.getElementById("recentlyDeletedPane").classList.contains("hidden")) {
      renderRecentlyDeletedList();
    }
  } catch (err) {
    showFriendlyError(err.message);
  }
}

async function performDeleteForever(trashId) {
  try {
    const res = await apiFetch("/api/videos/delete-forever", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ trash_id: trashId, confirm: true })
    });
    state.recentDeletedSlots = state.recentDeletedSlots.filter((s) => s.trash_id !== trashId);
    state.videos = res.videos || [];
    state.trashed = res.trashed_videos || [];
    updateRecentlyDeletedButton();
    renderVideosGrid();
    renderRecentlyDeletedList();
  } catch (err) {
    showFriendlyError(err.message);
  }
}

function renderVideosGrid() {
  const grid = document.getElementById("videosCardGrid");
  const empty = document.getElementById("videosEmptyState");
  const hasCards = state.videos.length > 0;
  const hasUndoSlots = state.recentDeletedSlots.length > 0;

  if (!hasCards && !hasUndoSlots) {
    grid.innerHTML = "";
    empty.classList.remove("hidden");
    return;
  }
  empty.classList.toggle("hidden", hasCards);

  const items = state.videos.map((v, idx) => ({ kind: "video", v: v, idx: idx }));
  const sortedSlots = state.recentDeletedSlots.slice().sort((a, b) => a.index - b.index);
  sortedSlots.forEach((slot) => {
    const pos = Math.max(0, Math.min(items.length, slot.index));
    items.splice(pos, 0, { kind: "undo", slot: slot });
  });

  grid.innerHTML = items.map((entry) => {
    if (entry.kind === "undo") {
      const s = entry.slot;
      return (
        '<article class="undo-slot-card" data-undo-trash="' + escapeHtml(s.trash_id) + '">' +
          '<p>Deleted \u201c' + escapeHtml(s.title) + '\u201d</p>' +
          '<div class="actions-row">' +
            '<button class="btn-primary btn-compact undo-delete-card-btn" data-trash="' + escapeHtml(s.trash_id) + '" type="button">Undo</button>' +
            '<button class="btn-secondary btn-compact dismiss-undo-btn" data-trash="' + escapeHtml(s.trash_id) + '" type="button">Dismiss</button>' +
          '</div>' +
        '</article>'
      );
    }
    const v = entry.v;
    const thumb = "/api/videos/thumb?path=" + encodeURIComponent(v.path);
    const st = escapeHtml(v.status || "Draft");
    const playBtn = (v.has_output && v.play_url)
      ? '<button class="btn-secondary btn-compact play-video-btn" data-title="' + escapeHtml(v.title) + '" data-play-url="' + escapeHtml(v.play_url) + '" type="button">Play</button>'
      : "";
    return (
      '<article class="video-card" data-video-path="' + escapeHtml(v.path) + '">' +
        '<img class="video-thumb" src="' + thumb + '" alt="' + escapeHtml(v.title) + '" />' +
        '<div class="video-card-body">' +
          '<h3>' + escapeHtml(v.title) + '</h3>' +
          '<div class="video-meta">' +
            '<span>' + escapeHtml(v.duration_human || "Just started") + '</span>' +
            '<span class="status-pill status-' + st + '">' + st + '</span>' +
          '</div>' +
          '<div class="actions-row" style="margin-top:auto;">' +
            '<button class="btn-primary btn-compact open-video-btn" data-path="' + escapeHtml(v.path) + '" type="button">Continue</button>' +
            playBtn +
            '<button class="btn-subtle-danger delete-video-btn" data-path="' + escapeHtml(v.path) + '" data-title="' + escapeHtml(v.title) + '" data-index="' + String(entry.idx) + '" type="button">Delete</button>' +
          '</div>' +
        '</div>' +
      '</article>'
    );
  }).join("");

  grid.querySelectorAll(".open-video-btn").forEach((btn) => {
    btn.addEventListener("click", () => openVideoWorkspace(btn.getAttribute("data-path")));
  });
  grid.querySelectorAll(".play-video-btn").forEach((btn) => {
    btn.addEventListener("click", () => openHomePlayOverlay(btn.getAttribute("data-title"), btn.getAttribute("data-play-url")));
  });
  grid.querySelectorAll(".delete-video-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = btn.getAttribute("data-path");
      const title = btn.getAttribute("data-title");
      const idx = Number(btn.getAttribute("data-index") || 0);
      openCardConfirm("Delete this video? You can undo this.", "Delete", () => performSoftDeleteVideo(p, title, idx));
    });
  });
  grid.querySelectorAll(".undo-delete-card-btn").forEach((btn) => {
    btn.addEventListener("click", () => performRestoreVideo(btn.getAttribute("data-trash")));
  });
  grid.querySelectorAll(".dismiss-undo-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tid = btn.getAttribute("data-trash");
      state.recentDeletedSlots = state.recentDeletedSlots.filter((s) => s.trash_id !== tid);
      renderVideosGrid();
    });
  });
}

function renderRecentlyDeletedList() {
  const host = document.getElementById("recentlyDeletedList");
  if (!state.trashed.length) {
    host.innerHTML = '<p class="lead">Nothing in Recently Deleted.</p>';
    return;
  }
  host.innerHTML = state.trashed.map((t) => (
    '<div class="scene-row" data-deleted-id="' + escapeHtml(t.trash_id) + '">' +
      '<strong>' + escapeHtml(t.title || t.name || "Untitled Video") + '</strong>' +
      '<div class="actions-row">' +
        '<button class="btn-primary btn-compact put-back-btn" data-trash="' + escapeHtml(t.trash_id) + '" type="button">Put Back</button>' +
        '<button class="btn-subtle-danger delete-forever-btn" data-trash="' + escapeHtml(t.trash_id) + '" type="button">Delete Forever</button>' +
      '</div>' +
    '</div>'
  )).join("");

  host.querySelectorAll(".put-back-btn").forEach((btn) => {
    btn.addEventListener("click", () => performRestoreVideo(btn.getAttribute("data-trash")));
  });
  host.querySelectorAll(".delete-forever-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tid = btn.getAttribute("data-trash");
      openCardConfirm("Delete forever? This can't be undone.", "Delete Forever", () => performDeleteForever(tid));
    });
  });
}

function openRecentlyDeletedPane() {
  document.getElementById("videosHomePane").classList.add("hidden");
  document.getElementById("newVideoFlow").classList.add("hidden");
  document.getElementById("videoWorkspacePane").classList.add("hidden");
  document.getElementById("recentlyDeletedPane").classList.remove("hidden");
  renderRecentlyDeletedList();
}

function showHomePane() {
  document.getElementById("videosHomePane").classList.remove("hidden");
  document.getElementById("recentlyDeletedPane").classList.add("hidden");
  document.getElementById("newVideoFlow").classList.add("hidden");
  document.getElementById("videoWorkspacePane").classList.add("hidden");
  document.getElementById("liveEditPanel").classList.add("hidden");
  state.editingSceneId = null;
  loadVideosHome();
}

/* --------------------- ACTIVE VIDEO WORKSPACE + LIVE EDIT --------------------- */
async function openVideoWorkspace(projectPath, autoEditSceneId) {
  try {
    await apiFetch("/api/project", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project_path: projectPath })
    });
    state.activeProjectPath = projectPath;
    document.getElementById("videosHomePane").classList.add("hidden");
    document.getElementById("recentlyDeletedPane").classList.add("hidden");
    document.getElementById("newVideoFlow").classList.add("hidden");
    document.getElementById("videoWorkspacePane").classList.remove("hidden");
    await refreshActiveScenes();
    await refreshFinishedOutputs();
    if (autoEditSceneId) {
      openLiveEditor(autoEditSceneId);
    }
  } catch (err) {
    showFriendlyError(err.message);
  }
}

async function refreshActiveScenes() {
  const data = await apiFetch("/api/videos/scenes");
  state.activeVideoTitle = data.title || "Your Video";
  state.activeStyle = data.style || "realistic";
  markStyleChips("workspaceStyleChoices", state.activeStyle);
  state.scenes = data.scenes || [];
  document.getElementById("activeVideoTitle").textContent = state.activeVideoTitle;
  document.getElementById("activeVideoSubtitle").textContent =
    (state.scenes.length === 1 ? "1 scene" : state.scenes.length + " scenes") + " \u00b7 " + (data.duration_human || "Just started");
  renderScenesList();
}

function renderScenesList() {
  const host = document.getElementById("videoScenesList");
  if (!state.scenes.length) {
    host.innerHTML = '<p class="lead">No clips yet — tap Record a Take to add your first clip.</p>';
    return;
  }
  host.innerHTML = state.scenes.map((sc) => {
    const isEditing = state.editingSceneId === sc.id;
    const badge = sc.is_edited ? '<span class="status-pill status-Ready">Edited</span>' : "";
    return (
      '<div class="scene-row' + (isEditing ? " editing" : "") + '">' +
        '<div>' +
          '<strong>' + escapeHtml(sc.label) + '</strong> ' + badge +
          '<div class="lead">' + escapeHtml(sc.duration_human || "Just started") +
            (sc.speed_pct !== 100 ? " \u00b7 Speed " + sc.speed_pct + "%" : "") +
            (sc.volume_pct !== 100 ? " \u00b7 Volume " + sc.volume_pct + "%" : "") +
          '</div>' +
        '</div>' +
        '<button class="btn-secondary btn-compact edit-scene-btn" data-id="' + escapeHtml(sc.id) + '" type="button">Edit</button>' +
      '</div>'
    );
  }).join("");

  host.querySelectorAll(".edit-scene-btn").forEach((btn) => {
    btn.addEventListener("click", () => openLiveEditor(btn.getAttribute("data-id")));
  });
}

async function refreshFinishedOutputs() {
  try {
    const out = await apiFetch("/api/preview/outputs");
    const outsObj = (out && out.outputs && !Array.isArray(out.outputs)) ? out.outputs : null;
    const primary = out.primary_output || (outsObj && ((outsObj.web && outsObj.web.exists && outsObj.web) || (outsObj.master && outsObj.master.exists && outsObj.master))) || (Array.isArray(out.outputs) ? (out.outputs.find((o) => o.kind === "web") || out.outputs[0]) : null);
    state.hasOutputs = Boolean(out.export_enabled || out.has_outputs) && Boolean(primary);
    const playBtn = document.getElementById("playFinishedBtn");
    const dlLink = document.getElementById("downloadFinishedLink");
    const ytBtn = document.getElementById("shareYoutubeBtn");
    if (state.hasOutputs && primary) {
      playBtn.classList.remove("hidden");
      playBtn.setAttribute("data-url", primary.preview_url);
      dlLink.classList.remove("hidden");
      dlLink.href = primary.download_url || "/api/export/download?kind=default";
      ytBtn.classList.remove("hidden");
    } else {
      playBtn.classList.add("hidden");
      dlLink.classList.add("hidden");
      ytBtn.classList.add("hidden");
    }
  } catch (_) {}
}

function openLiveEditor(sceneId) {
  const sc = state.scenes.find((s) => s.id === sceneId) || state.scenes[0];
  if (!sc) return;
  state.editingSceneId = sc.id;
  state.editingSourceDur = Number(sc.source_duration || sc.effective_duration || 10);
  state.trimIn = sc.trim_in != null ? Number(sc.trim_in) : 0;
  state.trimOut = sc.trim_out != null ? Number(sc.trim_out) : state.editingSourceDur;
  state.speedPct = Number(sc.speed_pct || 100);
  state.volumePct = Number(sc.volume_pct || 100);

  document.getElementById("liveEditHeading").textContent = "Editing " + sc.label;
  document.getElementById("liveEditPanel").classList.remove("hidden");
  document.getElementById("undoEditWrap").classList.add("hidden");

  const vid = document.getElementById("liveEditVideo");
  if (sc.source_rel) {
    vid.src = "/api/preview/file?path=" + encodeURIComponent(sc.source_rel);
  }
  vid.playbackRate = state.speedPct / 100;
  vid.volume = Math.min(1, state.volumePct / 100);

  document.getElementById("liveSpeedSlider").value = String(state.speedPct);
  document.getElementById("liveSpeedReadout").textContent = state.speedPct + "%";
  document.getElementById("liveVolumeSlider").value = String(state.volumePct);
  document.getElementById("liveVolumeReadout").textContent = state.volumePct + "%";
  flashSaved("liveSavedBadge");
  updateTimelineUI();
  renderScenesList();
}

function updateTimelineUI() {
  const dur = Math.max(0.1, state.editingSourceDur || 1);
  const inPct = Math.max(0, Math.min(99, (state.trimIn / dur) * 100));
  const outPct = Math.max(inPct + 1, Math.min(100, (state.trimOut / dur) * 100));
  document.getElementById("trimInHandle").style.left = inPct + "%";
  document.getElementById("trimOutHandle").style.left = outPct + "%";
  const rangeEl = document.getElementById("liveTrimRange");
  rangeEl.style.left = inPct + "%";
  rangeEl.style.width = Math.max(1, outPct - inPct) + "%";
  const len = Math.max(0, state.trimOut - state.trimIn);
  document.getElementById("liveTrimReadout").textContent =
    "In " + fmtShortTime(state.trimIn) + " \u00b7 Out " + fmtShortTime(state.trimOut) + " \u00b7 Length " + fmtShortTime(len);
}

function scheduleAutosaveEdit() {
  if (!state.editingSceneId) return;
  const badge = document.getElementById("liveSavedBadge");
  badge.textContent = "Saving…";
  if (state.saveTimer) clearTimeout(state.saveTimer);
  state.saveTimer = setTimeout(async () => {
    try {
      const res = await apiFetch("/api/editor/update", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          segment_id: state.editingSceneId,
          trim_in: Number(state.trimIn.toFixed(3)),
          trim_out: Number(state.trimOut.toFixed(3)),
          speed: Number((state.speedPct / 100).toFixed(4)),
          volume: Number((state.volumePct / 100).toFixed(4))
        })
      });
      if (res.scene) {
        const idx = state.scenes.findIndex((s) => s.id === res.scene.id);
        if (idx >= 0) state.scenes[idx] = res.scene;
        renderScenesList();
      }
      flashSaved("liveSavedBadge");
    } catch (err) {
      showFriendlyError(err.message);
    }
  }, 160);
}

function pointerToSeconds(clientX) {
  const track = document.getElementById("liveTimelineTrack");
  const rect = track.getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
  return ratio * Math.max(0.1, state.editingSourceDur || 1);
}

async function doSplitAtPlayhead() {
  if (!state.editingSceneId) return;
  const vid = document.getElementById("liveEditVideo");
  const t = Number(vid.currentTime || (state.trimIn + state.trimOut) / 2);
  try {
    const res = await apiFetch("/api/editor/split", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        segment_id: state.editingSceneId,
        playhead: t,
        source_duration: state.editingSourceDur
      })
    });
    state.scenes = res.scenes || state.scenes;
    if (res.first) {
      state.trimIn = res.first.trim_in != null ? Number(res.first.trim_in) : 0;
      state.trimOut = res.first.trim_out != null ? Number(res.first.trim_out) : state.editingSourceDur;
    }
    document.getElementById("undoEditWrap").classList.remove("hidden");
    updateTimelineUI();
    renderScenesList();
    flashSaved("liveSavedBadge");
  } catch (err) {
    showFriendlyError(err.message);
  }
}

async function doResetClip() {
  if (!state.editingSceneId) return;
  try {
    const res = await apiFetch("/api/editor/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ segment_id: state.editingSceneId })
    });
    if (res.scene) {
      const idx = state.scenes.findIndex((s) => s.id === res.scene.id);
      if (idx >= 0) state.scenes[idx] = res.scene;
      openLiveEditor(res.scene.id);
      document.getElementById("undoEditWrap").classList.remove("hidden");
    }
  } catch (err) {
    showFriendlyError(err.message);
  }
}

async function doUndoEdit() {
  try {
    const res = await apiFetch("/api/editor/undo", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    state.scenes = res.scenes || [];
    document.getElementById("undoEditWrap").classList.add("hidden");
    renderScenesList();
    if (state.editingSceneId) {
      const still = state.scenes.find((s) => s.id === state.editingSceneId);
      if (still) openLiveEditor(still.id);
    }
    flashSaved("liveSavedBadge");
  } catch (err) {
    showFriendlyError(err.message);
  }
}

async function startMakeVideo(forDraft) {
  const card = forDraft ? document.getElementById("draftBuildProgress") : document.getElementById("buildProgressCard");
  const line = forDraft ? document.getElementById("draftBuildStatusLine") : document.getElementById("buildProgressLine");
  const fill = forDraft ? document.getElementById("draftBuildProgressFill") : document.getElementById("buildProgressFill");
  card.classList.remove("hidden");
  line.textContent = "Adding voices…";
  fill.style.width = "12%";

  try {
    if (forDraft && state.draftDir) {
      await apiFetch("/api/studio/build", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ draft_dir: state.draftDir })
      });
      fill.style.width = "100%";
      line.textContent = "All done!";
      document.getElementById("draftBuildFinished").classList.remove("hidden");
      await refreshFinishedOutputs();
      return;
    }

    await apiFetch("/api/videos/build", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    if (state.buildPollId) clearInterval(state.buildPollId);
    state.buildPollId = setInterval(async () => {
      try {
        const st = await apiFetch("/api/videos/build-status");
        line.textContent = st.message || "Making your video…";
        const pct = st.total > 0 ? Math.min(100, Math.round((st.step / st.total) * 100)) : 25;
        fill.style.width = pct + "%";
        if (!st.running) {
          clearInterval(state.buildPollId);
          state.buildPollId = null;
          if (st.error) {
            showFriendlyError(st.error);
          } else {
            fill.style.width = "100%";
            line.textContent = "Your video is ready!";
            await refreshFinishedOutputs();
            document.getElementById("buildDoneActions").classList.remove("hidden");
            const dl = document.getElementById("downloadFinishedLink");
            document.getElementById("buildDoneDownloadLink").href = dl.href;
          }
        }
      } catch (_) {}
    }, 600);
  } catch (err) {
    showFriendlyError(err.message);
  }
}

/* --------------------- NEW VIDEO 3-STEP FLOW --------------------- */
function setNewVideoStep(stepNum) {
  [1, 2, 3].forEach((n) => {
    const pill = document.getElementById("stepPill" + n);
    pill.classList.toggle("active", n === stepNum);
    pill.classList.toggle("done", n < stepNum);
    document.getElementById("newVideoStep" + n).classList.toggle("hidden", n !== stepNum);
  });
}

function openNewVideoFlow() {
  document.getElementById("videosHomePane").classList.add("hidden");
  document.getElementById("recentlyDeletedPane").classList.add("hidden");
  document.getElementById("videoWorkspacePane").classList.add("hidden");
  document.getElementById("newVideoFlow").classList.remove("hidden");
  setNewVideoStep(1);
  loadBankView();
  loadStudioConfig();
}

function updateStep1LocalStatus() {
  const cfg = state.studioConfig;
  const sel = document.getElementById("studioProvider");
  const box = document.getElementById("step1LocalStatus");
  const hdr = document.getElementById("studioTruthHeader");
  if (!cfg || !box) return;
  const chosen = (sel ? sel.value : cfg.default_provider || "ollama").toLowerCase();
  const isLocal = chosen === "local" || chosen === "ollama";
  if (isLocal) {
    if (cfg.local_model_ready) {
      box.className = "banner ok";
      box.textContent = cfg.local_model_friendly || "Using your computer's Qwen helper";
      if (hdr) {
        hdr.textContent = "Using Local (Ollama) \u00b7 " + (cfg.local_model || "auto");
      }
    } else {
      const ol = (cfg.local_ai && cfg.local_ai.backends && cfg.local_ai.backends.ollama) || {};
      box.className = "banner error";
      if (!ol.reachable) {
        box.textContent = "Your computer's writing helper isn't running yet — open Ollama on this computer and try again, or pick another option under Advanced.";
      } else if (!ol.models || !ol.models.length) {
        box.textContent = "Ollama is running, but no writing helper is downloaded yet — pull a Qwen download in Ollama, or pick another option under Advanced.";
      } else {
        box.textContent = "The local Qwen tag set under Settings -> Advanced isn't installed in Ollama — clear it in Settings or pull it in Ollama before drafting.";
      }
      if (hdr) {
        hdr.textContent = cfg.local_model_error || "Local Ollama helper not ready";
      }
    }
  } else {
    box.className = "banner info";
    box.textContent = "Using your selected writing option from Advanced.";
    if (hdr) {
      hdr.textContent = "Using " + chosen;
    }
  }
}

async function loadStudioConfig() {
  try {
    const cfg = await apiFetch("/api/studio/config");
    state.studioConfig = cfg;
    const sel = document.getElementById("studioProvider");
    if (cfg.default_provider && sel) {
      sel.value = cfg.default_provider;
    }
    updateStep1LocalStatus();
  } catch (_) {}
}

/* --------------------- RECORD VIEW + CAPTURE-TO-EDIT --------------------- */
async function loadDevices() {
  try {
    const inv = await apiFetch("/api/devices");
    const camSel = document.getElementById("cameraSelect");
    const micSel = document.getElementById("micSelect");
    camSel.innerHTML = (inv.cameras || []).map((c) => '<option value="' + escapeHtml(c.name) + '">' + escapeHtml(c.name) + '</option>').join("") || '<option value="">Default Camera</option>';
    micSel.innerHTML = (inv.microphones || []).map((m) => '<option value="' + escapeHtml(m.name) + '">' + escapeHtml(m.name) + '</option>').join("") || '<option value="">Default Microphone</option>';
  } catch (_) {}
}

async function startCameraPreview() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return;
  try {
    if (state.previewStream) return;
    const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
    state.previewStream = stream;
    const v = document.getElementById("livePreview");
    v.srcObject = stream;
  } catch (_) {}
}

async function toggleRecord() {
  const btn = document.getElementById("recordBtn");
  const note = document.getElementById("recordStatusNote");
  if (!state.recording) {
    try {
      await apiFetch("/api/capture/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          camera: document.getElementById("cameraSelect").value || null,
          mic: document.getElementById("micSelect").value || null
        })
      });
      state.recording = true;
      state.recordSeconds = 0;
      btn.textContent = "Stop Recording";
      note.textContent = "Recording now…";
      document.getElementById("recordTimerBadge").textContent = fmtClock(0);
      state.recordTimerId = setInterval(() => {
        state.recordSeconds += 1;
        document.getElementById("recordTimerBadge").textContent = fmtClock(state.recordSeconds);
      }, 1000);
    } catch (err) {
      showFriendlyError(err.message);
    }
  } else {
    try {
      if (state.recordTimerId) clearInterval(state.recordTimerId);
      state.recording = false;
      btn.textContent = "Start Recording";
      note.textContent = "Opening your new clip…";
      const res = await apiFetch("/api/capture/stop", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      note.textContent = "";
      if (res.live_edit_scene && res.project_path) {
        switchView("videos");
        await openVideoWorkspace(res.project_path, res.live_edit_scene.id);
      } else if (state.activeProjectPath) {
        switchView("videos");
        await openVideoWorkspace(state.activeProjectPath);
      }
    } catch (err) {
      showFriendlyError(err.message);
    }
  }
}

/* --------------------- PRESENTERS & VOICES (PHOTO CARDS — NO IDs) --------------------- */
function friendlyInitials(name) {
  const parts = String(name || "P").trim().split(/\s+/);
  return parts.slice(0, 2).map((p) => p.charAt(0).toUpperCase()).join("") || "P";
}

function renderPresenterCards(targetId, pairs) {
  const host = document.getElementById(targetId);
  if (!host) return;
  if (!pairs.length) {
    host.innerHTML = '<p class="lead">No people added yet — tap Add a Person to get started.</p>';
    return;
  }
  host.innerHTML = pairs.map((p, idx) => {
    const label = p.name || ("Person " + (idx + 1));
    const sel = (state.selectedPresenterName ? state.selectedPresenterName === label : idx === 0);
    const pic = p.avatar_url
      ? '<div class="avatar-pic"><img src="' + escapeHtml(p.avatar_url) + '" alt="' + escapeHtml(label) + '" /></div>'
      : '<div class="avatar-pic">' + escapeHtml(friendlyInitials(label)) + '</div>';
    const readyTag = p.complete ? '<span class="status-pill status-Done">Ready</span>' : '<span class="status-pill status-Draft">Needs photo or voice</span>';
    return (
      '<div class="photo-card' + (sel ? " selected" : "") + '" data-person="' + escapeHtml(label) + '">' +
        pic +
        '<strong>' + escapeHtml(label) + '</strong>' +
        readyTag +
      '</div>'
    );
  }).join("");
  host.querySelectorAll(".photo-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.selectedPresenterName = card.getAttribute("data-person") || "";
      renderPresenterCards("presenterPhotoGrid", state.bankPairs);
      renderPresenterCards("step1PresenterCards", state.bankPairs);
    });
  });
}

function renderVoiceCards(targetId, pairs, catalog) {
  const host = document.getElementById(targetId);
  if (!host) return;
  const seen = new Set();
  const items = [];
  (pairs || []).forEach((p) => {
    const label = p.voice_name || (p.name ? p.name + "'s Voice" : "");
    if (label && !seen.has(label)) {
      seen.add(label);
      items.push({ label: label, gender: p.gender || "" });
    }
  });
  (catalog || []).forEach((v) => {
    const label = v.label || v.name || "";
    if (label && !seen.has(label)) {
      seen.add(label);
      items.push({ label: label, gender: v.gender || "" });
    }
  });
  if (!items.length) {
    items.push({ label: "Warm Narrator (Recommended)", gender: "" });
  }
  host.innerHTML = items.map((v, idx) => {
    const sel = (state.selectedVoiceLabel ? state.selectedVoiceLabel === v.label : idx === 0);
    return (
      '<div class="photo-card' + (sel ? " selected" : "") + '" data-voice="' + escapeHtml(v.label) + '">' +
        '<strong>' + escapeHtml(v.label) + '</strong>' +
        '<button class="btn-secondary btn-compact play-voice-btn" data-voice-name="' + escapeHtml(v.label) + '" type="button">&#9654; Play</button>' +
      '</div>'
    );
  }).join("");

  host.querySelectorAll(".photo-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.selectedVoiceLabel = card.getAttribute("data-voice") || "";
      renderVoiceCards("voiceCardGrid", state.bankPairs, state.voiceCatalog);
      renderVoiceCards("step1VoiceCards", state.bankPairs, state.voiceCatalog);
    });
  });
  host.querySelectorAll(".play-voice-btn").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const audio = document.getElementById("voiceSampleAudio");
      audio.src = "/api/voices/preview?name=" + encodeURIComponent(btn.getAttribute("data-voice-name") || "Sample");
      audio.play().catch(() => {});
    });
  });
}

async function loadBankView() {
  try {
    const data = await apiFetch("/api/bank");
    state.bankPairs = data.pairs || [];
    state.voiceCatalog = data.voice_catalog || [];
    renderPresenterCards("presenterPhotoGrid", state.bankPairs);
    renderPresenterCards("step1PresenterCards", state.bankPairs);
    renderVoiceCards("voiceCardGrid", state.bankPairs, state.voiceCatalog);
    renderVoiceCards("step1VoiceCards", state.bankPairs, state.voiceCatalog);
  } catch (err) {
    showFriendlyError(err.message);
  }
}

/* --------------------- SETTINGS (KEYS, LOCAL AI, TAILSCALE, TRASH) --------------------- */
async function loadSettingsKeys() {
  const grid = document.getElementById("settingsKeysGrid");
  const banner = document.getElementById("settingsStatusBanner");
  try {
    const data = await apiFetch("/api/settings/keys");
    const list = data.providers || [];
    grid.innerHTML = list.map((p) => {
      const label = escapeHtml(p.label || p.provider);
      const masked = escapeHtml(p.masked_key || "");
      const statusTxt = p.configured ? "Ready" : "Not set up yet";
      const lastMsg = p.last_test_message ? '<div class="lead" style="margin-top:6px;">' + escapeHtml(p.last_test_message) + '</div>' : "";
      const urlField = p.supports_base_url
        ? '<div class="field" style="margin-top:8px;"><label>Server address</label><input class="key-baseurl-input" type="url" value="' + escapeHtml(p.base_url || "") + '" placeholder="https://..." /></div>'
        : "";
      return (
        '<div class="key-card" data-key-slot="' + escapeHtml(p.provider) + '">' +
          '<strong>' + label + '</strong> &middot; <span>' + statusTxt + '</span>' +
          '<div class="field" style="margin-top:8px;"><input class="key-secret-input" type="password" value="' + masked + '" placeholder="Paste key here" /></div>' +
          urlField +
          '<div class="actions-row">' +
            '<button class="btn-secondary btn-compact key-test-btn" type="button">Test Connection</button>' +
            '<button class="btn-secondary btn-compact key-clear-btn" type="button">Remove</button>' +
          '</div>' +
          lastMsg +
        '</div>'
      );
    }).join("");
    if (banner) {
      banner.className = "banner info hidden";
    }
  } catch (err) {
    if (banner) {
      banner.textContent = err.message;
      banner.className = "banner error";
    }
  }
}

async function refreshProjectsModal() {
  try {
    const data = await apiFetch("/api/projects");
    const active = data.projects || [];
    const trashed = data.trashed || [];
    const activeHost = document.getElementById("projectsManageList");
    const trashHost = document.getElementById("projectsTrashList");

    activeHost.innerHTML = active.length
      ? active.map((p) => (
          '<div class="scene-row">' +
            '<span><strong>' + escapeHtml(p.title || p.name) + '</strong> <small style="color:var(--muted);">(' + escapeHtml(p.name) + ')</small></span>' +
            '<button class="btn-danger btn-compact proj-del-btn" data-name="' + escapeHtml(p.name) + '" type="button">Delete</button>' +
          '</div>'
        )).join("")
      : '<p class="lead">No saved videos yet.</p>';

    trashHost.innerHTML = trashed.length
      ? trashed.map((t) => (
          '<div class="scene-row">' +
            '<span><strong>' + escapeHtml(t.title || t.name) + '</strong></span>' +
            '<div class="actions-row">' +
              '<button class="btn-secondary btn-compact proj-restore-btn" data-trash="' + escapeHtml(t.trash_id) + '" type="button">Restore</button>' +
              '<button class="btn-danger btn-compact proj-purge-btn" data-trash="' + escapeHtml(t.trash_id) + '" data-name="' + escapeHtml(t.name) + '" type="button">Remove Forever</button>' +
            '</div>' +
          '</div>'
        )).join("")
      : '<p class="lead">Nothing in recently deleted.</p>';
  } catch (_) {}
}

async function loadLocalAiStatus() {
  try {
    const data = await apiFetch("/api/settings/local-ai");
    const el = document.getElementById("localAiStatusList");
    const backends = data.backends || data || {};
    const ol = backends.ollama || {};
    const lms = backends.lmstudio || {};
    const comfy = backends.comfyui || {};
    const names = [];
    if (ol.reachable) {
      names.push(ol.ready ? ("Ollama ready (" + (ol.selected_model || "auto") + ")") : ("Ollama online — " + (ol.status || "needs setup")));
    }
    if (lms.reachable) names.push("LM Studio ready");
    if (comfy.reachable) names.push("ComfyUI ready");
    el.textContent = names.length ? names.join(" \u00b7 ") : "No local helper running right now (that's fine for editing your own clips).";
    const inp = document.getElementById("localModelInput");
    if (inp && document.activeElement !== inp) {
      inp.value = ol.configured_model || ol.local_model || "";
    }
  } catch (_) {}
}

async function loadTailscaleStatus() {
  try {
    const data = await apiFetch("/api/settings/tailscale");
    document.getElementById("tsEnableCheck").checked = Boolean(data.enabled);
    document.getElementById("tsStatusLine").textContent = data.url
      ? "Available at " + data.url
      : (data.enabled ? "Waiting for Tailscale on this computer" : "Off (this computer only)");
  } catch (_) {}
}

/* --------------------- EVENT WIRING --------------------- */
function bindEvents() {
  document.getElementById("navVideos").addEventListener("click", () => { switchView("videos"); showHomePane(); });
  document.getElementById("navRecord").addEventListener("click", () => switchView("record"));
  document.getElementById("tabBankBtn").addEventListener("click", () => switchView("presenters"));
  document.getElementById("navSettings").addEventListener("click", () => switchView("settings"));
  document.getElementById("dismissGlobalErrorBtn").addEventListener("click", hideFriendlyError);

  document.getElementById("startNewVideoBtn").addEventListener("click", openNewVideoFlow);
  document.getElementById("emptyStartNewBtn").addEventListener("click", openNewVideoFlow);
  document.getElementById("homeRecordBtn").addEventListener("click", () => switchView("record"));
  document.getElementById("emptyRecordBtn").addEventListener("click", () => switchView("record"));
  document.getElementById("recordAnotherTakeBtn").addEventListener("click", () => switchView("record"));
  document.getElementById("cancelNewVideoBtn").addEventListener("click", showHomePane);
  document.getElementById("backToVideosBtn").addEventListener("click", showHomePane);
  document.getElementById("openRecentlyDeletedBtn").addEventListener("click", openRecentlyDeletedPane);
  document.getElementById("backFromDeletedBtn").addEventListener("click", showHomePane);
  document.getElementById("homePlayDoneBtn").addEventListener("click", closeHomePlayOverlay);
  document.getElementById("homePlayOverlay").addEventListener("click", (ev) => {
    if (ev.target && ev.target.id === "homePlayOverlay") closeHomePlayOverlay();
  });
  document.getElementById("cardConfirmKeepBtn").addEventListener("click", closeCardConfirm);
  document.getElementById("cardConfirmOverlay").addEventListener("click", (ev) => {
    if (ev.target && ev.target.id === "cardConfirmOverlay") closeCardConfirm();
  });
  document.getElementById("cardConfirmActionBtn").addEventListener("click", async () => {
    const fn = state.pendingConfirmAction;
    closeCardConfirm();
    if (typeof fn === "function") await fn();
  });

  document.getElementById("lengthChoices").querySelectorAll(".choice-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      state.selectedMinutes = Number(chip.getAttribute("data-minutes") || 1);
      document.getElementById("lengthChoices").querySelectorAll(".choice-chip").forEach((c) => c.classList.remove("selected"));
      chip.classList.add("selected");
    });
  });

  bindStyleChips("styleChoices", (style) => {
    state.selectedStyle = style;
    markStyleChips("styleChoices", style);
  });

  bindStyleChips("workspaceStyleChoices", async (style) => {
    if (!state.activeProjectPath || style === state.activeStyle) {
      markStyleChips("workspaceStyleChoices", state.activeStyle);
      return;
    }
    try {
      const res = await apiFetch("/api/videos/style", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project_path: state.activeProjectPath, style: style })
      });
      state.activeStyle = res.style || style;
      markStyleChips("workspaceStyleChoices", state.activeStyle);
      flashSaved("liveSavedBadge");
    } catch (err) {
      markStyleChips("workspaceStyleChoices", state.activeStyle);
      showFriendlyError(err.message);
    }
  });

  document.getElementById("writeDraftBtn").addEventListener("click", async () => {
    const title = document.getElementById("newVideoTitle").value.trim() || "My New Video";
    const idea = document.getElementById("newVideoIdea").value.trim();
    if (!idea) {
      showFriendlyError("Write a sentence or two about your video first.");
      return;
    }
    const status = document.getElementById("step1StatusText");
    status.textContent = "Writing your draft…";
    try {
      const res = await apiFetch("/api/studio/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: title,
          topic: idea,
          target_minutes: state.selectedMinutes,
          provider: document.getElementById("studioProvider").value,
          visual_gen: document.getElementById("studioVisualGen").value,
          style: state.selectedStyle
        })
      });
      state.draftDir = res.draft_dir;
      const outline = document.getElementById("draftOutlineBox");
      outline.innerHTML = "<h3>" + escapeHtml(title) + "</h3><p>" + escapeHtml(res.script_preview || "Your draft is ready to check.") + "</p>";
      status.textContent = "";
      setNewVideoStep(2);
    } catch (err) {
      status.textContent = "";
      showFriendlyError(err.message);
    }
  });

  document.getElementById("backToStep1Btn").addEventListener("click", () => setNewVideoStep(1));
  document.getElementById("approveDraftBtn").addEventListener("click", async () => {
    if (!state.draftDir) return;
    try {
      await apiFetch("/api/studio/approve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ draft_dir: state.draftDir })
      });
      setNewVideoStep(3);
    } catch (err) {
      showFriendlyError(err.message);
    }
  });

  document.getElementById("makeDraftVideoBtn").addEventListener("click", () => startMakeVideo(true));
  document.getElementById("draftMakeAnotherBtn").addEventListener("click", openNewVideoFlow);
  document.getElementById("makeVideoBtn").addEventListener("click", () => startMakeVideo(false));
  document.getElementById("buildDoneAnotherBtn").addEventListener("click", openNewVideoFlow);

  document.getElementById("playFinishedBtn").addEventListener("click", () => {
    const url = document.getElementById("playFinishedBtn").getAttribute("data-url");
    if (!url) return;
    const card = document.getElementById("finishedPreviewCard");
    const vid = document.getElementById("previewPlayer");
    vid.src = url;
    card.classList.remove("hidden");
    vid.play().catch(() => {});
  });
  document.getElementById("buildDonePlayBtn").addEventListener("click", () => document.getElementById("playFinishedBtn").click());
  document.getElementById("closeFinishedPreviewBtn").addEventListener("click", () => {
    document.getElementById("previewPlayer").pause();
    document.getElementById("finishedPreviewCard").classList.add("hidden");
  });

  document.getElementById("shareYoutubeBtn").addEventListener("click", () => {
    document.getElementById("youtubeShareCard").classList.toggle("hidden");
  });
  document.getElementById("closeYoutubeBtn").addEventListener("click", () => {
    document.getElementById("youtubeShareCard").classList.add("hidden");
  });

  /* Live Editor controls */
  const liveVid = document.getElementById("liveEditVideo");
  liveVid.addEventListener("loadedmetadata", () => {
    if (liveVid.duration && !isNaN(liveVid.duration) && liveVid.duration > 0) {
      state.editingSourceDur = liveVid.duration;
      if (state.trimOut <= 0 || state.trimOut > liveVid.duration) {
        state.trimOut = liveVid.duration;
      }
      updateTimelineUI();
    }
  });
  liveVid.addEventListener("timeupdate", () => {
    const dur = Math.max(0.1, state.editingSourceDur || 1);
    const pct = Math.max(0, Math.min(100, (liveVid.currentTime / dur) * 100));
    document.getElementById("livePlayhead").style.left = pct + "%";
  });

  ["trimInHandle", "trimOutHandle"].forEach((hid) => {
    const el = document.getElementById(hid);
    el.addEventListener("pointerdown", (ev) => {
      state.draggingHandle = hid === "trimInHandle" ? "in" : "out";
      el.setPointerCapture(ev.pointerId);
    });
    el.addEventListener("pointermove", (ev) => {
      if (!state.draggingHandle) return;
      const t = pointerToSeconds(ev.clientX);
      if (state.draggingHandle === "in") {
        state.trimIn = Math.max(0, Math.min(state.trimOut - 0.1, t));
        liveVid.currentTime = state.trimIn;
      } else {
        state.trimOut = Math.min(state.editingSourceDur, Math.max(state.trimIn + 0.1, t));
        liveVid.currentTime = state.trimOut;
      }
      updateTimelineUI();
      scheduleAutosaveEdit();
    });
    el.addEventListener("pointerup", () => { state.draggingHandle = null; });
  });

  document.getElementById("setInPlayheadBtn").addEventListener("click", () => {
    state.trimIn = Math.max(0, Math.min(state.trimOut - 0.1, Number(liveVid.currentTime || 0)));
    updateTimelineUI();
    scheduleAutosaveEdit();
  });
  document.getElementById("setOutPlayheadBtn").addEventListener("click", () => {
    state.trimOut = Math.min(state.editingSourceDur, Math.max(state.trimIn + 0.1, Number(liveVid.currentTime || state.editingSourceDur)));
    updateTimelineUI();
    scheduleAutosaveEdit();
  });
  document.getElementById("splitPlayheadBtn").addEventListener("click", doSplitAtPlayhead);
  document.getElementById("resetClipBtn").addEventListener("click", doResetClip);
  document.getElementById("undoEditBtn").addEventListener("click", doUndoEdit);
  document.getElementById("liveEditDoneBtn").addEventListener("click", () => {
    liveVid.pause();
    document.getElementById("liveEditPanel").classList.add("hidden");
    state.editingSceneId = null;
    renderScenesList();
  });

  document.getElementById("liveSpeedSlider").addEventListener("input", (ev) => {
    state.speedPct = Number(ev.target.value || 100);
    document.getElementById("liveSpeedReadout").textContent = state.speedPct + "%";
    liveVid.playbackRate = state.speedPct / 100;
    scheduleAutosaveEdit();
  });
  document.querySelectorAll(".speed-quick").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.speedPct = Number(btn.getAttribute("data-speed") || 100);
      document.getElementById("liveSpeedSlider").value = String(state.speedPct);
      document.getElementById("liveSpeedReadout").textContent = state.speedPct + "%";
      liveVid.playbackRate = state.speedPct / 100;
      scheduleAutosaveEdit();
    });
  });
  document.getElementById("liveVolumeSlider").addEventListener("input", (ev) => {
    state.volumePct = Number(ev.target.value || 100);
    document.getElementById("liveVolumeReadout").textContent = state.volumePct + "%";
    liveVid.volume = Math.min(1, state.volumePct / 100);
    scheduleAutosaveEdit();
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      if (!document.getElementById("homePlayOverlay").classList.contains("hidden")) {
        closeHomePlayOverlay();
        return;
      }
      if (!document.getElementById("cardConfirmOverlay").classList.contains("hidden")) {
        closeCardConfirm();
        return;
      }
    }
    const panel = document.getElementById("liveEditPanel");
    if (panel.classList.contains("hidden")) return;
    const tag = (ev.target && ev.target.tagName) ? ev.target.tagName.toLowerCase() : "";
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    if (ev.code === "Space") {
      ev.preventDefault();
      if (liveVid.paused) { liveVid.play().catch(() => {}); } else { liveVid.pause(); }
    } else if (ev.key === "[") {
      ev.preventDefault();
      document.getElementById("setInPlayheadBtn").click();
    } else if (ev.key === "]") {
      ev.preventDefault();
      document.getElementById("setOutPlayheadBtn").click();
    } else if (ev.key === "s" || ev.key === "S") {
      ev.preventDefault();
      doSplitAtPlayhead();
    }
  });

  /* Record + Presenters + Settings actions */
  document.getElementById("recordBtn").addEventListener("click", toggleRecord);
  document.getElementById("addPersonBtn").addEventListener("click", () => document.getElementById("addPersonCard").classList.toggle("hidden"));
  document.getElementById("closeAddPersonBtn").addEventListener("click", () => document.getElementById("addPersonCard").classList.add("hidden"));
  document.getElementById("bankFromClipBtn").addEventListener("click", () => document.getElementById("clipPullCard").classList.toggle("hidden"));
  document.getElementById("closeClipPullBtn").addEventListener("click", () => document.getElementById("clipPullCard").classList.add("hidden"));

  document.getElementById("createPersonBtn").addEventListener("click", async () => {
    const name = document.getElementById("newPersonName").value.trim();
    if (!name) { showFriendlyError("Type a name first."); return; }
    try {
      await apiFetch("/api/bank/characters", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: name, notes: document.getElementById("newPersonNotes").value.trim() })
      });
      document.getElementById("addPersonCard").classList.add("hidden");
      document.getElementById("newPersonName").value = "";
      await loadBankView();
    } catch (err) {
      showFriendlyError(err.message);
    }
  });

  const provSel = document.getElementById("studioProvider");
  if (provSel) {
    provSel.addEventListener("change", updateStep1LocalStatus);
  }

  const localModelInp = document.getElementById("localModelInput");
  if (localModelInp) {
    localModelInp.addEventListener("change", async () => {
      try {
        await apiFetch("/api/settings/local-ai/save", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ backend: "ollama", local_model: localModelInp.value.trim() })
        });
        flashSaved("settingsSavedBadge");
        await loadLocalAiStatus();
        await loadStudioConfig();
      } catch (err) {
        showFriendlyError(err.message);
      }
    });
  }

  const testLocalBtn = document.getElementById("testLocalModelBtn");
  if (testLocalBtn) {
    testLocalBtn.addEventListener("click", async () => {
      const out = document.getElementById("localModelCheckResult");
      if (out) out.textContent = "Checking…";
      try {
        const res = await apiFetch("/api/model/check");
        if (out) {
          out.textContent = res.ok
            ? ("PASS — " + (res.selected_model || "ready"))
            : ("FAIL — " + (res.error || "Check failed"));
        }
      } catch (err) {
        if (out) out.textContent = "FAIL — " + err.message;
      }
    });
  }

  document.getElementById("tsEnableCheck").addEventListener("change", async (ev) => {
    try {
      await apiFetch("/api/settings/tailscale/toggle", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: Boolean(ev.target.checked) })
      });
      flashSaved("settingsSavedBadge");
      await loadTailscaleStatus();
    } catch (err) {
      showFriendlyError(err.message);
    }
  });
}

async function initSimpleStudio() {
  bindEvents();
  const params = new URLSearchParams(window.location.search);
  const pathParam = params.get("project");
  const segParam = params.get("segment");
  const isEditorRoute = window.location.pathname === "/editor";
  await loadVideosHome();
  if (pathParam) {
    await openVideoWorkspace(pathParam, segParam || undefined);
    if (isEditorRoute && !segParam && state.scenes.length) {
      openLiveEditor(state.scenes[0].id);
    }
  } else if (isEditorRoute) {
    if (state.videos.length) {
      await openVideoWorkspace(state.videos[0].path);
      if (state.scenes.length) openLiveEditor(state.scenes[0].id);
    } else {
      document.getElementById("videosHomePane").classList.add("hidden");
      document.getElementById("videoWorkspacePane").classList.remove("hidden");
      document.getElementById("liveEditPanel").classList.remove("hidden");
    }
  }
}

initSimpleStudio();
</script>
</body>
</html>
"""
