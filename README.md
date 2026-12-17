![PyScribe: a waveform whose loudest bar is a pen nib, and two speakers' voices settling into the lines of a transcript](https://raw.githubusercontent.com/tobiaswuerth/pyscribe/main/docs/header.svg)

# PyScribe: local meeting recorder and transcriber

[![CI](https://github.com/tobiaswuerth/pyscribe/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/tobiaswuerth/pyscribe/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/pyscribe-app)](https://pypi.org/project/pyscribe-app/)
[![Python](https://img.shields.io/pypi/pyversions/pyscribe-app?logo=python&logoColor=white)](https://pypi.org/project/pyscribe-app/)
[![Downloads](https://img.shields.io/pypi/dm/pyscribe-app)](https://pypistats.org/packages/pyscribe-app)
[![Coverage](https://img.shields.io/badge/coverage-100%25-brightgreen)](https://github.com/tobiaswuerth/pyscribe/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/tobiaswuerth/pyscribe)](https://github.com/tobiaswuerth/pyscribe/blob/main/LICENSE)

**Your meetings, transcribed on your own computer.** PyScribe records microphones and system audio
and turns them into a speaker-labelled transcript, a summary and Markdown notes. Tuned for German,
Swiss German and English; runs on Windows, macOS 14.2+ (Apple Silicon) and Linux.

![PyScribe: the recordings on the left, the selected recording and its five steps in the middle, the Recorder on the right](https://raw.githubusercontent.com/tobiaswuerth/pyscribe/main/docs/screenshot.png)

- **Records** every microphone and speaker at once, each to its own track, sharing them with
  Teams or Zoom.
- **Transcribes locally** with Whisper or NVIDIA Parakeet, on an NVIDIA GPU, an Apple Silicon GPU,
  the processor or [your own GPU worker](https://github.com/tobiaswuerth/pyscribe#remote-worker).
- **Separates speakers** with pyannote: `Speaker 1`, `Speaker 2`, … with timestamps.
- **Summarizes and titles** with Claude Code, Codex, Pi, OpenClaw or a command of your own, all
  run without tools, at a click or after each transcription.
- **Exports** plain text or Markdown with YAML front matter, straight into an Obsidian vault.
- **Finds** any recording by its words, typo-tolerant, and acts on many recordings at once.
- **Imports** audio files and the sound of videos, and **plays** any recording back as one stream.
- **Keeps your audio on your computer** ([what leaves it](https://github.com/tobiaswuerth/pyscribe#privacy)).

## Install

```sh
uv tool install --python 3.12 --torch-backend auto pyscribe-app  # with an NVIDIA GPU
uv tool install --python 3.12 --torch-backend cpu pyscribe-app   # without one, and on a Mac
pyscribe                                                         # start it
```

[uv](https://docs.astral.sh/uv/) also fetches the Python 3.12 PyScribe needs. The commands in this
file are the same in PowerShell, bash and zsh unless noted. The first transcription downloads its
model, 0.7 to 6.2 GB depending on the preset; speaker separation and summaries need a one-time
setup (see [First run](https://github.com/tobiaswuerth/pyscribe#first-run)).

- **Package:** `pyscribe-app`; `pyscribe` on PyPI is an unrelated package.
- **NVIDIA GPU:** `--torch-backend auto` installs the CUDA build of PyTorch the driver supports,
  about 5 GB including NVIDIA's cuBLAS 12 (0.6 GB), which the Whisper models need on the GPU.
  PyScribe starts on the GPU where an NVIDIA driver is installed and on the processor elsewhere;
  **Device** in the settings changes it.
- **No NVIDIA GPU:** use `--torch-backend cpu` (smaller). Where `auto` finds Intel or AMD graphics
  it picks PyTorch's build for them, which PyScribe does not use, and the install fails on Windows
  with Intel graphics and on Linux with AMD graphics.
- **Mac:** the CPU build is the only one; it includes Apple's GPU backend, which PyScribe tries
  first (see [Settings](https://github.com/tobiaswuerth/pyscribe#settings)). Intel Macs are not
  supported: PyTorch, ONNX Runtime and TorchCodec publish no current builds for them.
- **Update:** close PyScribe (Windows cannot replace a running program) and run your install line
  again with `--upgrade` at the end; uv does not keep `--torch-backend` for `uv tool upgrade`.
- **Remove:** `uv tool uninstall pyscribe-app`. Recordings, settings and models stay (see
  [Files](https://github.com/tobiaswuerth/pyscribe#files)).

| OS | Microphones | Speakers (system audio) | Needs |
|---|---|---|---|
| Windows | WASAPI, shared mode | WASAPI loopback | nothing |
| macOS 14.2+, Apple Silicon | Core Audio | Core Audio taps | microphone permission (PyScribe asks) and *Screen & System Audio Recording* permission when asked |
| Linux | PulseAudio / PipeWire | monitor sources | PulseAudio or PipeWire (`pipewire-pulse`); Qt for the window (Debian and Ubuntu: `libxcb-cursor0`, `libxkbcommon-x11-0`) |

## Start

```sh
pyscribe                             # desktop window
pyscribe --mode browser              # in the web browser; file and folder pickers become text fields
pyscribe --mode server --port 8080   # serve on localhost only, open nothing
```

`--settings <file>` uses another settings file. One PyScribe runs per settings file and per save
folder; a second one says which is taken. The browser and server modes print their address.
PyScribe runs in the terminal that starts it, and closing that terminal ends it. Its warnings and
errors are printed there and kept in `pyscribe.log` (see
[Files](https://github.com/tobiaswuerth/pyscribe#files)): attach that file to a bug report.

## Use

### Record

- **Recorder** (right panel): a live level meter per microphone and system audio output shows which
  one is active. Tick the ones to record, also during a recording. The refresh button finds newly
  plugged devices; a selected device that comes back is found on its own while nothing records.
  Devices with the same name are numbered (2), (3).
- **Record**, then **Pause**/**Resume** and **Stop**, which show only while a recording runs, under
  its clock (a pulsing dot while it records, a still one while paused). Each device is written to
  its own FLAC track, all on one clock (a device added later starts with silence). A lane
  per device draws what it records, so a device that captures nothing stands out as a flat line. A
  recording pauses while the computer sleeps (**Resume** continues it), and a speaker silent for a
  minute is pointed out: a call may use another output of the headset.
- **Shared devices:** PyScribe never takes a device exclusively; Teams, Zoom and other apps keep
  using it. A device that drops out (unplugged, switched away by a KVM switch, reset when a call
  starts) is reopened every 2 seconds and its track continues. On Windows and macOS that restarts
  the audio system, which interrupts the other devices for about a tenth of a second (their tracks
  keep their timing); while the device stays away, this is tried less often, at least every 30
  seconds.

### Transcribe

Transcription starts by itself after **Stop** (setting *Transcribe automatically*), or with
**Transcribe**; **Abort** stops a job at once, and **Transcript > Transcribe again** picks another
model for this recording. The **+** above the recordings adds an audio file, or the sound of a
video. All tracks are mixed before transcription; voices are numbered by first appearance:

```
[00:00:03] Speaker 1: Grüezi mitenand, wir beginnen mit dem Budget.
[00:00:09] Speaker 2: Danke. Ich habe zwei Fragen dazu.
```

The models load when first needed and stay in memory for the next transcription (a few GB of
RAM while PyScribe runs); only the one at work is on the GPU, so between transcriptions the
graphics card holds only CUDA's own few hundred MB. **Abort** frees them all at once.

### Work with recordings

- **The recording** (middle): its title (click to edit), date, inputs, models and audio size, and
  its way through five steps, **Record**, **Transcribe**, **Summarize**, **Export** and
  **Delete audio**: green when done, blue when it can be done now or runs, red while it records or
  when it failed, grey until it can be done. Once transcribed, Summarize, Export and Delete audio
  are all blue: each is up to you, and the audio can go last, once transcript, summary and note
  look right. Each step has one button where it makes sense; one with several actions
  opens a menu (copy the transcript, transcribe again, copy the summary, summarize again, copy or
  save the note). **Delete now** deletes the audio and keeps the transcript. The **...** menu, or a
  right click on the recording in the list, opens its folder, archives it or deletes it (both
  deletions ask first; neither can be undone). Summary, transcript and your own notes are three
  tabs; a new summary shows itself, and an empty transcript says so. The **Notes** tab holds what
  you type or paste (a chat from the meeting, say): the summary takes it into account, and the
  exported note leaves it out.
- **Listen:** a waveform player plays all tracks mixed into one stream, while the audio is kept;
  click the wave to play from there. It is mixed when it first plays and held in memory only, never
  written to disk.
- **Edit audio:** the pen beside the speed opens an editor to exclude parts (small talk, a break,
  another topic). Drag across the wave, or click and Shift-click, to select a part; drag its edges
  or move them with the arrow keys; **Include** or **Exclude** it, and **Save**. The overview below
  the wave zooms and scrolls, a selection plays in a loop, and excluded parts can be skipped while
  you listen. The audio stays whole on disk, but the player jumps over excluded parts, their lines
  leave the transcript, the search, the summary and the export, and a transcription hears them as
  silence. Times stay those of the recording.
- **The recordings** (left panel) show title, date, length and speakers, the five steps as small
  dots, and a running transcription's percentage. **Archive** takes a recording out of the list;
  **Archived** at its end shows them again, and **Unarchive** brings one back. The list is read
  again whenever the window comes to the front.
- **Window and panels:** the window opens as it was left, at its size or maximized; the first time
  at 1360 × 900, room for both side panels, or filling a smaller screen. Drag the edge of either
  side panel to resize it, or fold it to a narrow rail; widths and folds are kept for the next
  start. A window too narrow for the five steps folds the recordings first, then the Recorder,
  and opens them again, the Recorder first, once there is room; a panel folded by hand stays
  folded.
- **Several at once:** Ctrl-click (Cmd-click on a Mac) adds a recording to the selection,
  Shift-click selects a range: the middle pane then offers **Transcribe**, **Summarize**,
  **Save notes** (in a notes folder you pick), **Archive**, **Unarchive**, **Delete audio** and
  **Delete** for all of them. Each
  button says how many recordings it suits and leaves the others alone (a recording without audio
  is not transcribed, one with a transcript is not transcribed again), and says what it skipped and
  why.
- **Search** (above the recordings) finds recordings by any word of their title, date, devices,
  summary or transcript, whatever the case and accents ("muller" finds "Müller"). Each word must be
  found; parts of words match, so results come while you type; one typo is forgiven in words of five
  letters or more, two from nine; numbers match whole. Exact hits come first, title before summary
  before transcript, and a hit in the summary or transcript shows its line.

### Notes for Obsidian

**Export > Copy note as Markdown** gives title, summary and transcript with YAML front matter (date,
duration, recording, speakers, words, language, model, tags). The same menu saves the note as
`YYYYMMDD - title.md` in a notes folder (an Obsidian vault, say), offering the folders used before,
the latest first, and **Other folder...** for a new one; or copies it as plain text, or saves it as
`YYYYMMDD - title.txt` in a folder you pick. Saving again replaces the recording's note only when
you confirm, since you may have added to it; a note of that name from another recording, or one of
your own, is kept, and the new one is saved as `YYYYMMDD - title (2).md` (or `.txt`).
**Save audio…** saves the recording's tracks mixed into one `YYYYMMDD - title.mp3`, without the
parts excluded; a file of that name is kept, and the new one is numbered.

## First run

- **Models** download with the first transcription, 0.7 to 6.2 GB each; the start screen says which
  and how big. `german-turbo` and `swiss-german` are converted after the download and so take the
  space twice: the download stays in `~/.cache/huggingface` (deletable once converted), the
  converted copy goes to PyScribe's cache; for `swiss-german` about 6.2 GB plus 3 GB.
- **Speaker separation** uses
  [pyannote speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1),
  which needs a free Hugging Face token. *Setup needed* beside **Settings** leads to the steps: create an
  account, accept the model's terms, create a Read token, paste it, **Check and save**. The token is
  stored where Hugging Face's own tools look (`HF_TOKEN` also works). Or turn off *Separate
  speakers*.
- **Summaries** run through [Claude Code](https://claude.com/claude-code) by default: install it and
  run `claude` once to log in. PyScribe uses that login (an `ANTHROPIC_API_KEY` in the environment
  is removed for the call, so a key alone does not work) and runs it with no tools, no MCP servers
  and no saved session, capped at USD 2 per summary. A summary is written in the recording's
  language, with sections for summary, decisions, action items and open questions, and titles an
  untitled recording.
- **Other summarizers** (settings, *Summarize with*): a transcript is untrusted text that may tell a
  tool to act, so each runs without tools, in an empty folder, with the transcript on standard input
  only, never on its command line.

  | Tool | How PyScribe runs it |
  |---|---|
  | Codex | `codex exec` in its read-only sandbox; no session saved, your `config.toml` and rules not loaded; web search, the shell, plugins, apps, browser and computer use, sub-agents and every other tool Codex 0.162 lists off. A later Codex may add tools PyScribe does not know to switch off. |
  | Pi | `pi --print` with every tool, extension, MCP server, skill, prompt template and context file (`AGENTS.md`, `CLAUDE.md`) off and no session saved; built from Pi's documentation. |
  | OpenClaw | `openclaw agent exec` with every tool denied, no skills and no workspace files injected; built from OpenClaw's documentation. |
  | Your own command | gets the instructions and the transcript as UTF-8 on standard input and answers, in UTF-8, with Markdown notes, the title first as a `# ` heading, or with JSON (`title`, `summary_markdown`). It is split into arguments as your system splits a command line (on Windows: quotes group words, `\"` is a quote) and runs with no shell in between unless it is a `.cmd` or `.bat` file (a program given as a relative path is looked for from PyScribe's own working folder, a bare name on the `PATH`). It runs in an empty temporary folder, so give the files among its arguments as full paths. Make sure it cannot use tools on the transcript. |

  A model goes by the tool's own name (empty: its default) and may hold letters, digits and
  `. _ : / @ + -` only, since a Windows shell could act on anything else. Every summarizer, Claude
  Code included, ends with all it started (on Windows in a job object, elsewhere in a process group
  of its own); it gets 10 minutes and may answer with up to 16 MB.

## Settings

| Setting | Meaning |
|---|---|
| Recordings folder | where recordings go (default `Documents/PyScribe`); a click opens it, **Change** picks another |
| Transcribe automatically | start a job when a recording stops or a file is added |
| Transcribe on | *This PC* or *Remote worker* (URL and token) |
| Device | *Graphics card (GPU)* or *Processor (CPU)* of the computer that transcribes (*Worker device* for a remote worker); Parakeet always uses the CPU |
| Transcribe on the Apple GPU | Apple Silicon Macs only, on by default and experimental: Whisper and speaker separation run on the Mac's GPU (Metal); a job that fails there runs again on the processor, and the setting turns off, saying why |
| Language, Model | German or English and one of its [models](https://github.com/tobiaswuerth/pyscribe#models) |
| Separate speakers | name voices Speaker 1, 2, … (pyannote counts them) |
| Summarize automatically | off by default; on: each transcription that ends well is summarized, a new one replacing the old; a summary that fails says why on its recording |
| Summarize with | Claude Code (default), Codex, Pi, OpenClaw or your own command |
| Model, Command | the tool's model id: `haiku` for Claude Code unless changed (`sonnet` is more thorough), `gpt-6.2-sol` for Codex, empty for the others' own defaults; or your own command line |
| Notes folders | the last eight folders Markdown notes were saved in, offered in **Export**, the latest first; **Add folder** adds one, the x takes one off the list (its notes stay) |
| Delete audio automatically | *Never* (default), *After the transcription*, *After the summary*, *After the export* (once its note is saved), *After 1 day*, *7 days* or *30 days* (counted from the recording): deletes the audio of recordings with a readable transcript, keeping transcript and notes; never of one only recorded, being transcribed or whose last transcription failed or was stopped. Applies to the recordings already there, asking first how many lose their audio at once; checked at the start, every hour, after each change and after each transcription |
| Check for updates | *On* (default): once a day PyScribe asks PyPI for the newest version and, if it is newer, shows it above **Settings** with how to update; the x hides it until the next version |

## Models

Word error rate (WER) and speed of PyScribe's pipeline (batched, with voice detection) on FLEURS
dev clips, normalised for case and punctuation (and ß as ss). GPU: 100 clips on an RTX 4090; CPU:
30 clips on an i9-14900K.

| Language | Preset | Model | WER | Speed (x real time) |
|---|---|---|---|---|
| German | `german-turbo` (default) | [primeline/whisper-large-v3-turbo-german](https://huggingface.co/primeline/whisper-large-v3-turbo-german) | 3.95 % GPU, 2.8 % CPU | 94 GPU, 2.9 CPU |
| German | `swiss-german` | [matildecs/whisper-large-stt4sg](https://huggingface.co/matildecs/whisper-large-stt4sg) | 6.0 % (Standard German) | 31 GPU |
| German | `parakeet-cpu` | NVIDIA Parakeet TDT 0.6B v3, int8 | 8.2 % | 14 CPU |
| English | `english-distil` (default) | [distil-whisper/distil-large-v3.5](https://huggingface.co/distil-whisper/distil-large-v3.5) | 4.24 % GPU, 6.7 % CPU | 107 GPU, 2.7 CPU |
| English | `english-parakeet` | NVIDIA Parakeet TDT 0.6B v2, int8 | 11.1 % | 12 CPU |
| both | `multilingual-large-v3` | OpenAI Whisper large-v3 | 4.26 % German, 4.10 % English | 31 GPU |

- `german-turbo` writes "ss" for "ß" (Swiss spelling). `swiss-german` writes dialect as Standard
  German (about 20 % WER reported on dialect test sets).
- Parakeet is the option for slow computers. `english-parakeet` writes numbers as words and keeps
  filler words, which FLEURS counts as errors.
- Tested, not adopted: Qwen3-ASR-1.7B (German 4.10 % at 6.6x, conflicting dependencies), Whisper
  large-v3-turbo for English (4.44 %, slower than Distil), Parakeet v3 for English (14 %).
- FLEURS is read speech; meetings score worse with every model.

## Remote worker

On a computer with a GPU, installed as above:

```sh
export PYSCRIBE_WORKER_TOKEN="a long random secret"   # bash, zsh
# PowerShell: $env:PYSCRIBE_WORKER_TOKEN = "a long random secret"
pyscribe-worker --host 0.0.0.0   # port 41738; --port and --data-dir change them
```

- **Token:** your own secret of at least 16 characters (the worker refuses a shorter one), for
  example from `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Windows asks whether
  to let the worker through the firewall when it starts on `0.0.0.0`.
- **Speakers:** the worker separates them itself, so it needs the Hugging Face token too: accept the
  speaker model's terms (see [First run](https://github.com/tobiaswuerth/pyscribe#first-run)), then
  log in once on the worker with `uvx --from huggingface_hub hf auth login` (uv installs only
  PyScribe's own commands, not `hf`) or set `HF_TOKEN`. Without one, PyScribe refuses a
  job with *Separate speakers* before uploading it.
- **Connect:** in PyScribe, set **Transcribe on** to *Remote worker*, enter the URL (for example
  `http://gpu-box:41738`) and the token, and **Save**. PyScribe uploads the tracks, follows the job,
  fetches the transcript and deletes the job on the worker; a job left behind when PyScribe closed
  is followed again at the next start. Run the same version on both sides: if they differ in a way
  that matters, PyScribe says which one to update.
- **Security:** the API is plain HTTP with a bearer token: use it on a trusted network or behind a
  TLS proxy or VPN. The token is stored in plain text in the settings file.

## Privacy

Recording, transcription and speaker separation run on your computer. What leaves it:

- Hugging Face is asked for model updates whenever a transcription starts (downloads happen on
  first use), with your stored token if there is one; PyScribe also checks that token against the
  speaker model's terms.
- The transcript, to the summarizer you chose (Anthropic through Claude Code by default), only when
  you press **Summarize** or turn on *Summarize automatically*.
- The audio, to your own worker, only if **Transcribe on** is *Remote worker*.
- PyPI is asked once a day which version of PyScribe is the newest, to show when an update is out;
  nothing about you or your recordings is sent. **Check for updates** in Settings turns it off.

Nothing else; the telemetry of ONNX Runtime and pyannote is switched off.

## Files

| What | Where (Windows · macOS · Linux) | Owner and lifecycle |
|---|---|---|
| Recordings | `<save folder>/<YYYY-MM-DD_HH-MM-SS>/`: a FLAC track per device (`NN-mic-….flac`, `NN-system-….flac`; an added file: `01-audio.<ext>`, the sound of a video: `01-audio.flac`), `recording.json` (tracks, length, the parts excluded), `transcription.json`, `transcript.txt`, `transcript.json`, `notes.json` (title, summary, your notes from the Notes tab, archived, where its last 16 notes were saved), `recognition.json` | Written by PyScribe; deleted from the app or by you; a recording's audio also by *Delete audio automatically*. After a crash the audio up to the crash is kept and the recording shows as *Interrupted*. `recognition.json` keeps the words of a transcription stopped while it looked for speakers, for the next one with the same model and language; it is deleted once a transcript is saved or the audio is deleted. |
| Saved notes | `YYYYMMDD - title.md` in a notes folder, or `.txt` where a text note was saved | Written when you save a note, under a new name or over one you agreed to replace; yours from then on: PyScribe never deletes them. |
| Saved audio | `YYYYMMDD - title.mp3` in a folder you pick | Written when you save a recording's audio, under a name no file there has; yours from then on: PyScribe never deletes it. |
| Settings | `%LOCALAPPDATA%\PyScribe\settings.json` · `~/Library/Application Support/PyScribe/` · `~/.config/PyScribe/` | Written on every change, and the window's size when PyScribe closes; delete to reset. |
| Instance locks | `settings.lock` next to the settings file; `.pyscribe.lock` in the save folder; `worker.lock` in the worker's data folder | Never written; the OS releases them when PyScribe or the worker exits, even after a crash, so a leftover file is harmless. |
| Log | `pyscribe.log` in `%LOCALAPPDATA%\PyScribe\Logs` · `~/Library/Logs/PyScribe` · `~/.local/state/PyScribe/log` | Written while PyScribe runs; kept to 1 MB plus three older files (`pyscribe.log.1` to `.3`). |
| Converted models | `%LOCALAPPDATA%\PyScribe\Cache\models` · `~/Library/Caches/PyScribe/models` · `~/.cache/PyScribe/models` | Written on first use of a preset that needs conversion; delete to convert again. |
| Downloaded models, Hugging Face token | `~/.cache/huggingface` | Managed by `huggingface_hub`. |
| Worker jobs | `worker` next to `models` in the cache folder above, on the worker (`--data-dir` changes it) | Deleted once the client fetched the result; finished jobs, and uploads that never completed, older than a day are purged when the worker starts and when the next job arrives. |
| Conversion staging | `models/ct2/<name>.partial-<pid>` in the converted models folder above (gigabytes) | Written by the engine converting a model; renamed into place when complete, and removed when the conversion ends or fails. One left by a killed engine is removed once older than 6 hours, the next time that model is prepared. |
| Import staging | `.<file>.partial` in the new recording's folder | Written while PyScribe copies or decodes an imported file; renamed into place when complete, removed with the folder if the import fails. |
| Write temporaries | `.<name>.<8 characters>.tmp` next to the file being written (settings, a recording's files, saved notes) | Written by every save, then renamed over the file; removed at once if the save fails. One a killed PyScribe left in a recording's folder is removed once older than an hour, when the recording is next listed or written; elsewhere it stays until you delete it. |
| Summary folders | `pyscribe-summary-*` in the system's temp folder | Created as the working folder of a summarizer (it holds the tool's schema or instructions, never the transcript); removed when the summary ends. One that Windows will not let go of (a virus scanner reading it) stays, and the log names it. |
| Deleted recordings | `.deleting-…` folders in the save folder | A recording is renamed to this while its files are removed; one left by a crash is removed the next time PyScribe reads the folder. |

## Limitations

- **Mixed languages:** Whisper may skip passages not in the chosen language.
- **No headset:** the microphone also hears the speakers, so remote voices are in the mix twice
  with a slight delay. Recognition usually copes; a headset is cleaner.
- **Microphone indicator:** the level meters keep every microphone open, so the OS shows
  "microphone in use" while PyScribe runs. Nothing is stored unless you record. A Bluetooth headset
  whose microphone is open switches to its call profile, which sounds worse for music.
- **No live transcript:** transcription starts when the recording stops.
- **macOS and Linux** capture is tested in CI against virtual devices (BlackHole, PulseAudio null
  sinks); Windows also on real hardware.

## Troubleshooting

- **No GPU, or a CUDA error:** set **Device** to *Processor (CPU)*, or use a remote worker. If the
  computer has an NVIDIA GPU, PyTorch may be the CPU build (for example after a plain
  `pip install`, or an upgrade that lost the backend): run the install line again with
  `--reinstall` at the end.
- **"cuBLAS 12 ... not installed"** (or `cublas64_12.dll` / `libcublas.so.12` not found): run the
  install line again with `--reinstall` at the end.
- **The Apple GPU turned itself off:** a transcription failed on the Mac's GPU and succeeded on the
  processor. The settings show the error; turn it on again to retry, for example after an update
  of PyScribe.
- **"Setup needed" beside Settings:** speaker separation lacks its Hugging Face token; follow the
  steps there, or turn off *Separate speakers*.
- **macOS: microphones record silence.** macOS asks whether the app PyScribe was started from
  (Terminal, iTerm, Visual Studio Code, ...) may use the microphone; PyScribe asks for it when its
  window opens. After *Don't Allow*, the microphones pane says so and **Open microphone settings**
  opens System Settings > Privacy & Security > Microphone: turn that app on, quit it (Cmd+Q) and
  start PyScribe again from it.
- **macOS: speakers record silence:** allow *Screen & System Audio Recording* for the same app in
  System Settings > Privacy & Security, then quit it and start PyScribe again.
- **Linux: the window does not open** ("Could not load the Qt platform plugin xcb"): install the Qt
  libraries (Debian and Ubuntu: `sudo apt install libxcb-cursor0 libxkbcommon-x11-0`), or use
  `pyscribe --mode browser`, which needs no Qt.
- **Linux lists no devices:** PyScribe needs a PulseAudio or PipeWire server (`pipewire-pulse`);
  `pactl info` must answer.

## Contributing

Setup, the gate and its sessions, the code layout, CI and releases:
[CONTRIBUTING.md](https://github.com/tobiaswuerth/pyscribe/blob/main/CONTRIBUTING.md).

## License

MIT, see [LICENSE](https://github.com/tobiaswuerth/pyscribe/blob/main/LICENSE).
