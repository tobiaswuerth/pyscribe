![PyScribe: a waveform whose loudest bar is a pen nib, and two speakers' voices settling into the lines of a transcript](https://raw.githubusercontent.com/tobiaswuerth/pyscribe/main/docs/header.svg)

# PyScribe: local meeting recorder and transcriber

[![CI](https://github.com/tobiaswuerth/pyscribe/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/tobiaswuerth/pyscribe/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/pyscribe-app)](https://pypi.org/project/pyscribe-app/)
[![Python](https://img.shields.io/pypi/pyversions/pyscribe-app?logo=python&logoColor=white)](https://pypi.org/project/pyscribe-app/)
[![Downloads](https://img.shields.io/pypi/dm/pyscribe-app)](https://pypistats.org/packages/pyscribe-app)
[![Coverage](https://img.shields.io/badge/coverage-100%25-brightgreen)](https://github.com/tobiaswuerth/pyscribe/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/tobiaswuerth/pyscribe)](https://github.com/tobiaswuerth/pyscribe/blob/main/LICENSE)

**Your meetings, transcribed on your own computer.** PyScribe records microphones and system audio
side by side and turns them into a speaker-labelled transcript, a summary and Markdown notes. Tuned
for German, Swiss German and English; runs on Windows, macOS 14.2+ (Apple Silicon) and Linux.

![PyScribe: the recordings on the left, a meeting's five steps, player and summary in the middle, the Recorder with ticked microphone and speakers on the right](https://raw.githubusercontent.com/tobiaswuerth/pyscribe/main/docs/screenshot.png)

- **Records** every microphone and speaker at once, each to its own track, while Teams or Zoom
  keep using them.
- **Transcribes locally** with Whisper or NVIDIA Parakeet, on an NVIDIA or Apple GPU, the processor
  or [your own GPU worker](https://github.com/tobiaswuerth/pyscribe#remote-worker), and
  **separates speakers** with pyannote.
- **Cuts** small talk and breaks out in an audio editor, without touching the recording on disk.
- **Summarizes and titles** with Claude Code, Codex, Pi, OpenClaw or your own command, each run
  without tools.
- **Exports** Markdown with YAML front matter into an Obsidian vault, plain text, or the audio as
  MP3.
- **Finds** any recording by its words, typo-tolerant, and acts on many recordings at once.
- **Keeps your audio on your computer** ([what leaves it](https://github.com/tobiaswuerth/pyscribe#privacy)).

## Install

```sh
uv tool install --python 3.12 --torch-backend auto pyscribe-app  # with an NVIDIA GPU
uv tool install --python 3.12 --torch-backend cpu pyscribe-app   # without one, and on a Mac
pyscribe                                                         # start it
```

- **[uv](https://docs.astral.sh/uv/)** also fetches Python 3.12; the commands here are the same in
  PowerShell, bash and zsh unless noted. `pyscribe` on PyPI is another project.
- **NVIDIA GPU:** `auto` installs the CUDA build of PyTorch the driver supports, about 5 GB with
  NVIDIA's cuBLAS 12, which Whisper needs on the GPU. **Device** in Settings switches to the
  processor.
- **No NVIDIA GPU:** use `cpu`. `auto` would pick PyTorch's build for Intel or AMD graphics, which
  PyScribe does not use and which fails to install on Windows with Intel and Linux with AMD graphics.
- **Mac:** the CPU build includes Apple's GPU backend, which PyScribe tries first. Intel Macs are
  not supported: PyTorch, ONNX Runtime and TorchCodec publish no current builds for them.
- **First use** downloads the transcription model, 0.7 to 6.2 GB by preset; speaker separation and
  summaries need a one-time setup ([First run](https://github.com/tobiaswuerth/pyscribe#first-run)).
- **Update:** PyScribe says when a new version is out. Close it (Windows cannot replace a running
  program) and run your install line again with `--upgrade`; `uv tool upgrade` forgets
  `--torch-backend`. **Remove:** `uv tool uninstall pyscribe-app` keeps recordings, settings and
  models ([Files](https://github.com/tobiaswuerth/pyscribe#files)).

| OS | Microphones | Speakers (system audio) | Needs |
|---|---|---|---|
| Windows | WASAPI, shared mode | WASAPI loopback | nothing |
| macOS 14.2+, Apple Silicon | Core Audio | Core Audio taps | microphone and *Screen & System Audio Recording* permission (asked for) |
| Linux | PulseAudio / PipeWire | monitor sources | PulseAudio or PipeWire (`pipewire-pulse`); Qt for the window (Debian, Ubuntu: `libxcb-cursor0`, `libxkbcommon-x11-0`) |

## Start

```sh
pyscribe                             # desktop window
pyscribe --mode browser              # in the web browser; file and folder pickers become text fields
pyscribe --mode server --port 8080   # serve on localhost only, open nothing
```

`--settings <file>` uses another settings file. One PyScribe runs per settings file and per save
folder; a second one says which is taken. PyScribe lives in the terminal that starts it: closing
that ends it. Warnings and errors go there and to `pyscribe.log`
([Files](https://github.com/tobiaswuerth/pyscribe#files)), which belongs in a bug report.

## Use

Recordings on the left, the selected one in the middle, the Recorder on the right. Both side panels
resize and fold to a rail; a narrow window folds them itself.

- **Record:** tick microphones and speakers in the Recorder (live meters show which hear something;
  ticks can change mid-recording), then **Record**, **Pause**/**Resume**, **Stop**; the ticked
  devices turn red while it runs. Each device gets its own FLAC track on one clock, drawn as a lane
  so a silent device stands out; a speaker silent for a minute is pointed out (a call may use
  another output of the headset). Sleep pauses a recording.
- **Shared devices:** PyScribe never takes a device exclusively. One that drops out (unplugged, a
  KVM switch, a call app's reset) is reopened every 2 seconds, later at least every 30, and its
  track goes on with silence in between. On Windows and macOS each try restarts the audio system,
  interrupting the other devices for about 0.1 s; their tracks keep their timing.
- **Transcribe:** after **Stop** (*Transcribe automatically*) or with **Transcribe**; the arrow
  beside it, and **Transcript > Transcribe again**, pick another model for this recording alone, of
  either language. **Abort** stops it; **+** above the recordings adds an audio file or a video's
  sound. The tracks are mixed and voices numbered as they appear:

  ```
  [00:00:03] Speaker 1: Grüezi mitenand, wir beginnen mit dem Budget.
  [00:00:09] Speaker 2: Danke. Ich habe zwei Fragen dazu.
  ```

  Models load when first needed and stay in RAM (a few GB) for the next job; only the one at work
  is on the GPU. **Abort** frees them all.
- **Five steps:** **Record**, **Transcribe**, **Summarize**, **Export** and **Delete audio** are
  green when done, blue when up next or running, red while recording or after a failure, grey
  otherwise. Each has its button or menu (copy, transcribe again, summarize again, save the note).
  **Delete** removes the audio and keeps the transcript; **...** or a right click in the list opens
  the folder, archives or deletes the recording. Deletions ask first and cannot be undone.
  **Archived** at the end of the list shows archived recordings, and **Unarchive** brings one back.
- **Summary, Transcript, Notes:** in **Notes** you type or paste, say a chat from the meeting; the
  summary takes it into account, the exported note leaves it out.
- **Listen:** the player mixes all tracks in memory; click the wave to play from there; the speed
  switches between 1×, 1.5× and 2×.
- **Edit audio:** the pen beside the speed opens the editor.

  ![The audio editor: a zoomable wave with one part excluded (striped) and one selected (blue), an overview strip, Include, Exclude and Unselect, and playback controls](https://raw.githubusercontent.com/tobiaswuerth/pyscribe/main/docs/editor.png)

  Drag across the wave, or click and Shift-click, to select; drag its edges or move them with ←
  and →; **Include** or **Exclude** it, then **Save**. The strip below zooms and scrolls (drag its
  edges, or drag out a range), as do the wheel and Ctrl+wheel. A selection plays in a loop, and
  excluded parts can be skipped while listening. They stay on disk, but the player skips them, their
  lines leave transcript, search, summary and export, and a new transcription hears silence there.
  Times stay those of the recording.
- **Several at once:** Ctrl-click (Cmd-click on a Mac) adds a recording to the selection,
  Shift-click selects a range; the middle pane then offers **Transcribe**, **Summarize**,
  **Save notes** (in a notes folder you pick), **Archive**, **Unarchive**, **Delete audio** and
  **Delete** for all of them. Each button counts the recordings it suits and says what it skipped
  and why.
- **Search** matches every word in title, date, devices, summary or transcript, whatever the case
  and accents ("muller" finds "Müller"), parts of words as you type; one typo is forgiven from five
  letters, two from nine; numbers match whole, the last one also from its start. Title hits come
  first, then summary and transcript hits, with their line.
- **Export:** copy the note as Markdown with YAML front matter (date, duration, recording,
  speakers, words, language, model, tags) or as text; save it as `YYYYMMDD - title.md` in a notes
  folder (an Obsidian vault, say; folders used before come first) or as `.txt`; or **Save audio…**
  as one `YYYYMMDD - title.mp3` without the excluded parts. A recording's note is replaced only
  when you confirm; any other file of that name is kept, and the new one is numbered
  (`YYYYMMDD - title (2).md`).

## First run

- **Models** download with the first transcription, 0.7 to 6.2 GB; the start screen says which and
  how big. `german-turbo` and `swiss-german` are converted afterwards and take the space twice: the
  download in `~/.cache/huggingface` (deletable once converted) and the converted copy in
  PyScribe's cache (`swiss-german`: 6.2 plus 3 GB).
- **Speaker separation** uses
  [pyannote speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1),
  which needs a free Hugging Face token: *Setup needed* beside **Settings** walks through it
  (account, accept the model's terms, Read token, **Check and save**). The token is stored where
  Hugging Face's tools look; `HF_TOKEN` works too. Or turn off *Separate speakers*.
- **Summaries** run through [Claude Code](https://claude.com/claude-code) by default: install it
  and run `claude` once to log in. PyScribe uses that login (it drops `ANTHROPIC_API_KEY` for the
  call, so a key alone does not work) with no tools, MCP servers or saved session, capped at USD 2.
  A summary is in the recording's language (summary, decisions, action items, open questions) and
  titles an untitled recording.

A transcript is untrusted text that may tell a tool to act, so every summarizer runs without tools,
in an empty temporary folder, with the transcript and your notes on standard input, never on its
command line:

| Summarizer | How PyScribe runs it |
|---|---|
| Codex | `codex exec` in its read-only sandbox, no session saved, your `config.toml` and rules not loaded; web search, shell, plugins, apps, browser and computer use, sub-agents and every other tool Codex 0.162 lists are off (a later Codex may add tools PyScribe does not know). |
| Pi | `pi --print` with every tool, extension, MCP server, skill, prompt template and context file (`AGENTS.md`, `CLAUDE.md`) off and no session saved. |
| OpenClaw | `openclaw agent exec` with every tool denied, no skills and no workspace files. |
| Your own command | Reads instructions, transcript and your notes as UTF-8 on standard input; answers in UTF-8 with Markdown (title first, as a `# ` heading) or JSON (`title`, `summary_markdown`). Split as your system splits a command line (Windows: quotes group words, `\"` is a quote), run without a shell unless it is a `.cmd` or `.bat`, in an empty folder: give files as full paths. Make sure it cannot use tools on the transcript. |

Models go by the tool's own names (empty: its default), in letters, digits and `. _ : / @ + -`
only, since a Windows shell could act on anything else. Every summarizer ends with all it started
(a job object on Windows, a process group elsewhere), gets 10 minutes and up to 16 MB of answer.

## Settings

| Setting | Meaning |
|---|---|
| Recordings folder | where recordings go (default `Documents/PyScribe`); click to open, **Change** to move on |
| Transcribe automatically | on: a job starts when a recording stops or a file is added |
| Transcribe on | *This PC* or *Remote worker* (URL and token) |
| Device | *Graphics card (GPU)* or *Processor (CPU)* of the computer that transcribes; Parakeet always uses the processor |
| Transcribe on the Apple GPU | Apple Silicon, on, experimental: Whisper and speaker separation on Metal; a job that fails there reruns on the processor and turns this off, saying why |
| Language, Model | German or English, and one of its [models](https://github.com/tobiaswuerth/pyscribe#models) |
| Separate speakers | name voices Speaker 1, 2, … (pyannote counts them) |
| Summarize automatically | off; on: each good transcription is summarized, replacing the summary before |
| Summarize with, Model, Command | Claude Code (`haiku`; `sonnet` is more thorough), Codex (`gpt-6.2-sol`), Pi or OpenClaw (empty: their default), or your own command line |
| Notes folders | the last eight folders notes went to, offered in **Export**; **Add folder…** adds one, the x drops one (its notes stay) |
| Delete audio automatically | *Never* (default), *After the transcription*, *After the summary*, *After the export*, *After 1 day*, *7 days* or *30 days*: only recordings with a readable transcript, never one being transcribed or whose last transcription failed or stopped; transcript and notes stay. Also applies to existing recordings, after saying how many; checked at start, hourly, on each change and after each transcription |
| Check for updates | on: PyPI is asked once a day for the newest version, shown above **Settings** until its x hides it |

## Models

Word error rate (WER) and speed of PyScribe's pipeline (batched, with voice detection) on FLEURS
dev clips, normalised for case and punctuation (and ß as ss); GPU: 100 clips on an RTX 4090, CPU:
30 clips on an i9-14900K. FLEURS is read speech; meetings score worse with every model.

| Language | Preset | Model | WER | Speed (× real time) |
|---|---|---|---|---|
| German | `german-turbo` (default) | [primeline/whisper-large-v3-turbo-german](https://huggingface.co/primeline/whisper-large-v3-turbo-german) | 3.95 % GPU, 2.8 % CPU | 94 GPU, 2.9 CPU |
| German | `swiss-german` | [matildecs/whisper-large-stt4sg](https://huggingface.co/matildecs/whisper-large-stt4sg) | 6.0 % (Standard German) | 31 GPU |
| German | `parakeet-cpu` | NVIDIA Parakeet TDT 0.6B v3, int8 | 8.2 % | 14 CPU |
| English | `english-distil` (default) | [distil-whisper/distil-large-v3.5](https://huggingface.co/distil-whisper/distil-large-v3.5) | 4.24 % GPU, 6.7 % CPU | 107 GPU, 2.7 CPU |
| English | `english-parakeet` | NVIDIA Parakeet TDT 0.6B v2, int8 | 11.1 % | 12 CPU |
| both | `multilingual-large-v3` | OpenAI Whisper large-v3 | 4.26 % German, 4.10 % English | 31 GPU |

`german-turbo` writes "ss" for "ß" (Swiss spelling); `swiss-german` writes dialect as Standard
German (about 20 % WER reported on dialect test sets). Parakeet is the option for slow computers;
`english-parakeet` writes numbers as words and keeps filler words, which FLEURS counts as errors.
Tested and not adopted: Qwen3-ASR-1.7B (German 4.10 % at 6.6×, conflicting dependencies), Whisper
large-v3-turbo for English (4.44 %, slower than Distil), Parakeet v3 for English (14 %).

## Remote worker

On a computer with a GPU, installed as above:

```sh
export PYSCRIBE_WORKER_TOKEN="a long random secret"   # bash, zsh
# PowerShell: $env:PYSCRIBE_WORKER_TOKEN = "a long random secret"
pyscribe-worker --host 0.0.0.0   # port 41738; --port and --data-dir change them
```

- **Token:** a secret of at least 16 characters, for example from
  `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Windows asks whether to let the
  worker through the firewall when it starts on `0.0.0.0`.
- **Speakers:** the worker separates them itself, so it needs the Hugging Face token too: accept
  the speaker model's terms ([First run](https://github.com/tobiaswuerth/pyscribe#first-run)), then
  log in once on the worker with `uvx --from huggingface_hub hf auth login` or set `HF_TOKEN`.
  Without one, PyScribe refuses a job with *Separate speakers* before uploading it.
- **Connect:** set **Transcribe on** to *Remote worker*, enter the URL (for example
  `http://gpu-box:41738`) and the token, and **Save**. PyScribe uploads the tracks, follows the
  job, fetches the transcript and deletes the job on the worker; a job left behind when PyScribe
  closed is followed again at the next start. Run the same version on both sides: PyScribe says
  which one to update when they differ in a way that matters.
- **Security:** plain HTTP with a bearer token: use it on a trusted network or behind a TLS proxy or
  VPN. The token is stored in plain text in the settings file.

## Privacy

Recording, transcription and speaker separation run on your computer. What leaves it:

- Hugging Face is asked for model updates when a transcription starts (downloads happen on first
  use), with your token if there is one; PyScribe also checks that token against the speaker
  model's terms.
- The transcript and your notes from the **Notes** tab go to the summarizer you chose (Anthropic
  through Claude Code by default), only when you press **Summarize** or turn on
  *Summarize automatically*.
- The audio goes to your own worker, only if **Transcribe on** is *Remote worker*.
- PyPI is asked once a day for the newest version number of PyScribe; nothing about you or your
  recordings is sent. **Check for updates** turns it off.

Nothing else; the telemetry of ONNX Runtime and pyannote is switched off.

## Files

| What | Where (Windows · macOS · Linux) | Owner and lifecycle |
|---|---|---|
| Recordings | `<save folder>/<YYYY-MM-DD_HH-MM-SS>/`: a FLAC track per device (`NN-mic-….flac`, `NN-system-….flac`; imported: `01-audio.<ext>` or `01-audio.flac`), `recording.json` (tracks, length, excluded parts), `transcription.json`, `transcript.txt`, `transcript.json`, `notes.json` (title, summary, your notes, archived, its last 16 saved notes), `recognition.json`, `waveform.json` | Written by PyScribe; deleted by you, in the app or by hand, and audio also by *Delete audio automatically*. A crash keeps the audio so far and marks the recording *Interrupted*. `recognition.json` keeps the words of a transcription stopped while looking for speakers, for the next one with the same model, language and excluded parts, until a transcript is saved or the audio deleted. `waveform.json` keeps the wave the player and the editor draw (about 0.5 MB an hour), so they need not decode the audio; it is made anew when missing and goes with the audio. |
| Saved notes and audio | `YYYYMMDD - title.md`, `.txt` or `.mp3` in a folder you pick | Written when you save, under a free name or over the recording's note once you agree; yours from then on: PyScribe never deletes them. |
| Settings | `%LOCALAPPDATA%\PyScribe\settings.json` · `~/Library/Application Support/PyScribe/` · `~/.config/PyScribe/` | Written on every change and the window's size on closing; delete to reset. |
| Instance locks | `settings.lock` beside the settings, `.pyscribe.lock` in the save folder, `worker.lock` in the worker's data folder | Never written; released by the system when the program exits, even after a crash; a leftover file is harmless. |
| Log | `pyscribe.log` in `%LOCALAPPDATA%\PyScribe\Logs` · `~/Library/Logs/PyScribe` · `~/.local/state/PyScribe/log` | Kept to 1 MB plus `pyscribe.log.1` to `.3`. |
| Models | converted: `%LOCALAPPDATA%\PyScribe\Cache\models` · `~/Library/Caches/PyScribe/models` · `~/.cache/PyScribe/models`; downloaded, and the Hugging Face token: `~/.cache/huggingface` | Converted on a preset's first use (delete to convert again); downloads are managed by `huggingface_hub`. |
| Worker jobs | `worker` beside `models` in that cache folder, on the worker (`--data-dir` moves it) | Deleted once the client has the result; jobs and unfinished uploads older than a day are purged at the worker's start and with the next job. |
| Temporaries | `.<name>.<8 characters>.tmp` beside a file being saved; `.<file>.partial` while importing; `models/ct2/<name>.partial-<pid>` while converting (gigabytes); `.deleting-…` while deleting a recording; `pyscribe-summary-*` in the temp folder while summarizing | Renamed into place or removed when the step ends or fails. Left by a killed PyScribe: a `.tmp` in a recording's folder goes after an hour, a `.partial-<pid>` after 6 hours (when the model is next prepared), a `.deleting-…` folder at the next read of the save folder; other `.tmp` files stay until you delete them. A summary folder Windows will not let go of (a virus scanner reading it) stays, and the log names it. |

## Limitations

- **Mixed languages:** Whisper may skip passages not in the chosen language.
- **No headset:** the microphone also hears the speakers, so remote voices are in the mix twice with
  a slight delay. Recognition usually copes; a headset is cleaner.
- **Microphone indicator:** the level meters keep every microphone open, so the system shows
  "microphone in use" while PyScribe runs; nothing is stored unless you record. A Bluetooth headset
  whose microphone is open switches to its call profile, which sounds worse for music.
- **No live transcript:** transcription starts when the recording stops.
- **Tested hardware:** macOS and Linux capture is tested in CI against virtual devices (BlackHole,
  PulseAudio null sinks); Windows also on real hardware.

## Troubleshooting

- **No GPU, or a CUDA error:** set **Device** to *Processor (CPU)*, or use a remote worker. With an
  NVIDIA GPU, PyTorch may be the CPU build (after a plain `pip install`, or an upgrade that lost the
  backend): run the install line again with `--reinstall` at the end. The same fixes
  **"cuBLAS 12 ... not installed"** (`cublas64_12.dll` or `libcublas.so.12` not found).
- **The Apple GPU turned itself off:** a transcription failed on the Mac's GPU and worked on the
  processor. Settings show the error; turn it on to retry, for example after an update.
- **macOS records silence:** macOS asks whether the app PyScribe was started from (Terminal, iTerm,
  Visual Studio Code, …) may use the microphone; after *Don't Allow*, **Open microphone settings**
  in the Recorder leads to System Settings > Privacy & Security > Microphone (for speakers:
  *Screen & System Audio Recording*). Turn that app on, quit it (Cmd+Q) and start PyScribe again.
- **Linux: no window** ("Could not load the Qt platform plugin xcb"): install the Qt libraries
  (Debian, Ubuntu: `sudo apt install libxcb-cursor0 libxkbcommon-x11-0`), or use
  `pyscribe --mode browser`.
- **Linux lists no devices:** PyScribe needs a PulseAudio or PipeWire server (`pipewire-pulse`);
  `pactl info` must answer.

## Contributing

Setup, the gate, the code layout, CI and releases:
[CONTRIBUTING.md](https://github.com/tobiaswuerth/pyscribe/blob/main/CONTRIBUTING.md).

## License

MIT, see [LICENSE](https://github.com/tobiaswuerth/pyscribe/blob/main/LICENSE).
