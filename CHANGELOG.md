# Changelog

## 2.0.0 - 2026-12-05

PyScribe is now a desktop app instead of a set of command-line scripts. Nothing from 1.x carries
over: recordings, settings and commands are new.

### Added

- A window in three panes: recordings on the left (searchable; older ones behind "Show older"),
  the selected recording in the middle, and every microphone and speaker (system audio) on the
  right with a live level meter. Devices can be switched on and off during a recording; each is
  recorded to its own FLAC track, all aligned on one clock.
- Record, pause, resume and stop, with a choice of save folder.
- For each recording: an editable title, its status, words, speakers and audio size, and one row
  of actions: transcribe (again, with any model), abort, summarize, copy the text, copy as
  Markdown, delete the audio or the whole recording. Existing audio and video files can be added.
- Summaries by Claude through the Claude Code command line (`claude`, Haiku or Sonnet): sections
  for summary, decisions, action items and open questions; the summary also names an untitled
  recording. Stored in `notes.json` with the title.
- Copy as Markdown: title, summary and transcript with YAML front matter, for Obsidian or any
  Markdown notes.
- Transcribe a recording again with another model, without changing the default.
- Delete the audio files of a transcribed recording (keeping the transcript), or a whole
  recording; both ask for confirmation.
- Transcription on this PC or on a remote PyScribe worker (`pyscribe-worker`, port 41738 by
  default), each on the GPU or the CPU, in German or English. Model presets for German (default), Swiss German,
  English and multilingual Whisper, plus fast CPU models, chosen by measured word error rate.
- Speaker separation with pyannote; voices are counted automatically and named Speaker 1, 2, ...
- First-run guidance: the start screen says when the chosen model downloads with the first
  transcription, and how big it is. Speaker separation explains the free Hugging Face token step
  by step in the settings, checks the token against the model's terms and stores it where
  Hugging Face's own tools find it; a "Setup needed" button in the header leads there. A local
  transcription that would fail for lack of the token is refused at once, with the fix.
- Recovery after a crash: the audio up to the crash is kept and the recording shows as
  interrupted.
- Only one instance runs per settings file.
- Runs on Windows, macOS and Linux. On Linux, microphones and speakers are recorded through
  PulseAudio or PipeWire; on macOS (14.2 or later), microphones through Core Audio and speakers
  through Core Audio taps, which need the System Audio Recording permission.
- Published on PyPI as `pyscribe-app`; `pyscribe --version` and `pyscribe-worker --version`.
- Continuous integration on Windows, macOS and Linux: the gate (`uv run nox`) with 100 % line
  and branch coverage, each test file alone, the lowest dependency versions and the built
  package, plus real recordings from virtual audio devices on macOS and Linux. Merging a dated
  version to main publishes it to PyPI and GitHub Releases. Git hooks via prek.
- The package ships a `py.typed` marker, and starlette, huggingface_hub and ctranslate2, which
  PyScribe imports itself, are declared dependencies. A gate check keeps every import declared.
- A weekly CI run tests the newest versions of all dependencies (`uv run nox -s highest`), as
  `uv tool install` would install them. Releases plan the PyPI upload and the GitHub release
  separately, so a run that failed halfway is finished by the next one.
- README: what leaves the computer, troubleshooting, uninstalling, shell examples for macOS and
  Linux, and that macOS means Apple Silicon. `SECURITY.md`, `CONTRIBUTING.md`, issue and pull
  request templates.

### Robustness

- A device that is unplugged during a recording is flagged; the other tracks keep recording.
- Recording never takes a device exclusively, so call apps can use the same microphone.
- A device that drops out during a recording (unplugged, or reset when a call app starts) is
  opened again every 2 seconds and its track continues once audio arrives; the level meters
  recover the same way.
- A full or vanished save drive stops the recording with a message instead of silently losing
  audio; Stop keeps what was written.
- One damaged run folder, status file or truncated recording no longer stops the app from
  starting.
- Short network outages and proxy errors while following a remote job are retried, including
  while fetching the transcript.
- Settings and recording files written by a newer 2.x version can still be read by an older one.
- An engine process ends by itself if the app is killed, so it does not keep the GPU busy.
- Choosing the GPU on a computer without one fails at once, before any model loads, with a
  message to choose the CPU.
- The Whisper models run on the GPU with any CUDA build of PyTorch, including the CUDA 13 builds
  `--torch-backend auto` installs on current NVIDIA drivers: PyScribe brings the CUDA 12 cuBLAS
  that their engine (CTranslate2) needs.
- A copied, renamed or restored recording folder is its own recording; changing it no longer
  touches the original. Nothing written after a recording was deleted brings its folder back.
- Settings and recording files saved with a byte order mark (as some Windows editors do) are
  read normally. Deleting audio that another program holds names the file and can be repeated.
- Many recordings in one second are listed in order; selecting a recording no longer reads the
  whole folder a second time.

### Security and privacy

- The worker refuses a request without the right token before reading its upload, so nobody
  without the token can fill its disk. Track names that would overwrite the job's own files are
  refused.
- The app answers only requests addressed to this computer (no DNS rebinding), and its pages
  load images only from the app itself: an image link in a summary cannot call out.
- ONNX Runtime's telemetry is turned off; on Linux it otherwise writes a device id into the cache.
  So is pyannote's, which otherwise reports every speaker separation (audio duration, speaker
  settings, a session id) to its server.
- Summaries: a hung `claude` (also one started through npm's `.cmd` shim) is ended after the
  timeout; one summary per recording runs at a time; titles from Claude are cleaned and limited
  like typed ones; unexpected answers give a message. Every front matter value is quoted.

### Reliability, from a full review

- Tracks stay within 40 ms of the shared clock: a stalled audio callback no longer shifts a track,
  a device that opens late is padded exactly, and a device clock that runs fast or slow is
  corrected. Interfaces with more than two channels keep the level of a microphone on one input.
- Stop can be pressed again when saving the recording failed. A restarting sound server no longer
  ends every track; a device that returns at another sample rate is reported with the reason.
  The window stays responsive while a device opens. A failed import leaves no folder behind.
- A file another program holds open (virus scanner, player) no longer stops the start, leaves a
  finished job shown as failed, or half-deletes a recording. Settings written by a newer 2.x
  version fall back to defaults for values this version does not know.
- Remote worker: the job is deleted there only once the transcript is saved here; Abort is
  immediate during an upload; uploads are retried; a job left behind by a crash is cleaned up.
  The worker runs once per data folder and purges folders of interrupted uploads. An engine
  that hangs after finishing is ended.
- Interface: the title you are typing survives refreshes; the list keeps its scroll position;
  rows and devices work with the keyboard and screen readers; colours meet WCAG AA; closing the
  window ends a running summary; a sound server that is down at start shows a message instead of
  no window; `--port` is validated; a recording whose transcription could not start is still
  shown as saved, with what to fix.
