# PyScribe

PyScribe records any mix of microphones and speakers (system audio) and transcribes the recording
on your own computer or a GPU worker, with speakers separated. Claude Code, Codex, Pi, OpenClaw or
a command of your own can summarize and title it; the result copies as plain text or as a Markdown
note, and a typo-tolerant search finds any recording by its words. Tuned for German (including
Swiss German) and English. Windows, macOS 14.2+ (Apple Silicon) and Linux.

![PyScribe: recordings on the left, the selected recording in the middle, devices on the right](https://raw.githubusercontent.com/tobiaswuerth/pyscribe/main/docs/screenshot.png)

## Install

Install it with [uv](https://docs.astral.sh/uv/), which also fetches the Python 3.12 that
PyScribe needs. Windows, Linux and Apple Silicon Macs are supported; Intel Macs are not, as
PyTorch, ONNX Runtime and TorchCodec publish no current builds for them. The commands in this
file are the same in PowerShell, bash and zsh unless noted.

```sh
uv tool install --python 3.12 --torch-backend auto pyscribe-app  # with an NVIDIA GPU
uv tool install --python 3.12 --torch-backend cpu pyscribe-app   # without one, and on a Mac
```

The package is `pyscribe-app`; `pyscribe` on PyPI is an unrelated package. The install is about
5 GB with the CUDA build of PyTorch (NVIDIA's cuBLAS 12 is about 0.6 GB of it) and smaller with
the CPU build; models come on top (see [First run](https://github.com/tobiaswuerth/pyscribe#first-run)).

Then start it with `pyscribe`. To update, close PyScribe (Windows cannot replace a running
program) and run your install line again with `--upgrade` at the end, so that the PyTorch build
for your computer is chosen again (uv does not record `--torch-backend` for `uv tool upgrade`).
To remove it: `uv tool uninstall pyscribe-app` (recordings, settings and models stay; see
[Files](https://github.com/tobiaswuerth/pyscribe#files)).

`--torch-backend auto` installs the CUDA build of PyTorch that the NVIDIA driver supports.
Without an NVIDIA GPU, use `--torch-backend cpu`: where `auto` finds Intel or AMD graphics, it
picks PyTorch's build for them, which PyScribe does not use, and the install fails on Windows
with Intel graphics and on Linux with AMD graphics. On Windows and Linux, PyScribe also brings NVIDIA's cuBLAS for CUDA 12, which
the Whisper models need on the GPU. PyScribe starts with the GPU where an NVIDIA driver is
installed and with the processor elsewhere; **Device** in the settings changes it, and a
[remote worker](https://github.com/tobiaswuerth/pyscribe#remote-worker) lends a GPU. On a Mac,
`--torch-backend cpu` is the only build there is, and it includes Apple's GPU backend: PyScribe
runs the Whisper models and speaker separation on the Mac's GPU first (*Transcribe on the Apple
GPU*, experimental, on by default). If that fails, the job runs again on the processor, and the
setting turns itself off and says why.

| OS | Microphones | Speakers (system audio) | Needs |
|---|---|---|---|
| Windows | WASAPI, shared mode | WASAPI loopback | nothing |
| macOS 14.2+, Apple Silicon | Core Audio | Core Audio taps | microphone and *Screen & System Audio Recording* permission when asked |
| Linux | PulseAudio / PipeWire | monitor sources | PulseAudio or PipeWire (`pipewire-pulse`); Qt for the window (Debian and Ubuntu: `libxcb-cursor0`, `libxkbcommon-x11-0`) |

PyScribe never takes a device exclusively: Teams, Zoom and other apps keep using the same
microphone. A device that drops out (unplugged, switched away by a KVM switch, or reset when a
call starts) is reopened every 2 seconds and its track continues. On Windows and macOS, reaching
a device that was reset or came back takes a restart of the audio system, which interrupts the
other devices for about a tenth of a second (their tracks keep their timing); while a device
stays away, that restart is tried less and less often, at least every 30 seconds.

## Start

```sh
pyscribe                             # desktop window
pyscribe --mode browser              # in the web browser; file and folder pickers become text fields
pyscribe --mode server --port 8080   # serve on localhost only, open nothing
```

`--settings <file>` uses another settings file. One PyScribe runs per settings file and per save
folder: a second one says which is taken. The browser and server modes print the address they
serve.

PyScribe runs in the terminal that starts it; closing that terminal ends it. Its messages
(warnings, errors) are printed there and kept in `pyscribe.log` (see
[Files](https://github.com/tobiaswuerth/pyscribe#files)); attach that file to a bug report.

## Use

1. **Devices** (right pane): every microphone and speaker shows a live level meter, so the active
   one is easy to find. Click the ones to record, also during a recording. The refresh button
   finds newly plugged devices; a selected device that comes back is found on its own while
   nothing records. Two devices with the same name are numbered (2), (3).
2. **Record**, **Pause**/**Resume**, **Stop**. Each device is written to its own FLAC track, all
   on one clock; a device added later starts with silence so its track lines up. A recording
   pauses by itself while the computer sleeps (**Resume** continues it), and a speaker that has
   played nothing for a minute is pointed out: a call may use another output of the headset.
   While it records, the recording shows a lane per device with what it recorded so far, as a
   sound editor draws it, so a device that captures nothing stands out as a flat line.
3. **Transcribe** starts by itself after **Stop** (setting *Transcribe automatically*). The arrow
   next to it picks another model for this recording; **Abort** stops a job at once.
4. **The recording** (middle pane): edit its title; see status, length, words, speakers and audio
   size; then **Summarize**, **Copy text**, **Copy Markdown**, **Archive**, **Delete audio**
   (keeps the transcript) or **Delete** (both ask first, neither can be undone). The upload button
   above the recordings adds an existing audio file, or the sound of a video.
5. **The recordings** (left pane) show their date and length, and once transcribed their words
   and speakers. **Archive** takes a recording out of the list; **Show N archived recordings** at
   its end shows them again, and **Unarchive** brings one back. Ctrl-click (Cmd-click on a Mac)
   adds a recording to the selection, Shift-click selects a range: the middle pane then offers
   **Transcribe**, **Summarize**, **Save notes**, **Archive**, **Unarchive**, **Delete audio**
   and **Delete** for all of them. Each button says how many recordings it suits and leaves the
   others alone (a recording without audio is not transcribed, one with a transcript is not
   transcribed again); what it skipped is said, with the reason.
6. **Search** (above the recordings) finds recordings by every word they hold: title, date,
   devices, summary and transcript, whatever the case and accents ("muller" finds "Müller"). Each
   word of the search must be found; a word finds the words it is part of, so typing finds at
   once, and a typo is forgiven in words of five letters or more. Numbers match whole numbers.
   The best hits come first (exact before misspelled, title before summary before transcript), and
   a hit in the summary or the transcript shows the line it was found in.

All tracks are mixed before transcription; voices are numbered by first appearance:

```
[00:00:03] Speaker 1: Grüezi mitenand, wir beginnen mit dem Budget.
[00:00:09] Speaker 2: Danke. Ich habe zwei Fragen dazu.
```

**Copy Markdown** gives title, summary and transcript with YAML front matter (date, duration,
recording, speakers, words, language, model, tags), ready to paste into Obsidian. The arrow next
to it saves the note as a file, `YYYYMMDD - title.md`, in one of your notes folders (an Obsidian
vault, say), where Obsidian shows it at once: it offers each folder you saved a note in, the latest
first, and **Other folder...** for a new one. Saved again, the recording's note is
replaced only when you confirm, since you may have added to it; a note of that name from another
recording, or one of your own, is kept, and the new one is saved as `YYYYMMDD - title (2).md`.

## First run

- **Models** download with the first transcription, 0.7 to 6.2 GB each; the start screen says
  which and how big. `german-turbo` and `swiss-german` are converted after the download, so they
  take disk space twice: the download stays in `~/.cache/huggingface` (you may delete it once
  converted) and the converted copy goes to PyScribe's cache. For `swiss-german` that is about
  6.2 GB plus about 3 GB.
- **Speaker separation** uses [pyannote speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1),
  which needs a free Hugging Face token. *Setup needed* in the header leads to the steps: create
  an account, accept the model's terms, create a Read token, paste it, **Check and save**. The
  token is stored where Hugging Face's own tools look (`HF_TOKEN` also works). Or turn off
  *Separate speakers*.
- **Summaries** run through [Claude Code](https://claude.com/claude-code) by default: install it
  and run `claude` once to log in. PyScribe uses that login; an `ANTHROPIC_API_KEY` in the
  environment is removed for the call, so a key alone does not work. PyScribe calls it with no
  tools, no MCP servers and no saved session, capped at USD 2 per summary. A summary is written in
  the language of the recording and has sections for summary, decisions, action items and open
  questions; it also titles an untitled recording.
- **Other summarizers** (settings, *Summarize with*): the transcript is untrusted text that may
  tell a tool to act, so each runs without tools, in an empty folder, with the transcript on
  standard input only, never on its command line.

  | Tool | How PyScribe runs it |
  |---|---|
  | Codex | `codex exec` in its read-only sandbox, no session saved, your `config.toml` and rules not loaded, web search and the shell, plugins, apps, browser and computer use, sub-agents and every other tool that Codex 0.162 lists switched off. A later Codex may add tools PyScribe does not know to switch off. |
  | Pi | `pi --print` with every tool, extension, MCP server, skill, prompt template and context file (`AGENTS.md`, `CLAUDE.md`) off and no session saved; built from Pi's documentation. |
  | OpenClaw | `openclaw agent exec` with every tool denied, no skills and no workspace files injected; built from OpenClaw's documentation. |
  | Your own command | gets the instructions and the transcript on standard input and answers with the notes in Markdown, the title first as a `# ` heading, or as JSON (`title`, `summary_markdown`). It is split into arguments as your system splits a command line (on Windows: quotes group words, `\"` is a quote) and runs as you wrote it, with no shell in between unless it is a `.cmd` or `.bat` file: make sure it cannot use tools on the transcript. |

  A model goes by the tool's own name for it (empty: the tool's default) and may hold letters,
  digits and `. : / @ + -` only, since a Windows shell could act on anything else. Every
  summarizer, Claude Code included, ends with all it started: on Windows in a job object, elsewhere
  in a process group of its own; it gets 10 minutes and may answer with up to 16 MB.

## Privacy

Recording, transcription and speaker separation run on your computer. What leaves it:

- Hugging Face is asked for model updates whenever a transcription starts (downloads happen on
  first use), with your stored token if there is one; PyScribe also checks that token against the
  speaker model's terms.
- The transcript, to the summarizer you chose (Anthropic through Claude Code by default), only
  when you press **Summarize**.
- The audio, to your own worker, only if **Transcribe on** is *Remote worker*.

Nothing else; the telemetry of ONNX Runtime and pyannote is switched off.

## Settings

| Setting | Meaning |
|---|---|
| Save folder | where recordings go (default `Documents/PyScribe`); change it with **Change** under the recordings list, not in the settings panel |
| Notes folders | the folders notes were saved in, offered beside **Copy Markdown**, the latest first; listed under *Notes folders* in the settings, where **Add folder** adds one and the x takes one off the list (its notes stay) |
| Transcribe on | *This PC* or *Remote worker* (URL and token) |
| Device | *Graphics card (GPU)* or *Processor (CPU)* of the computer that transcribes; Parakeet always uses the CPU |
| Transcribe on the Apple GPU | Apple Silicon Macs only, on by default and experimental: Whisper and speaker separation run on the Mac's GPU (Metal); a job that fails there runs again on the processor, and the setting turns off, saying why |
| Language, Model | German or English and one of its models, see below |
| Separate speakers | name voices Speaker 1, 2, … (pyannote counts them) |
| Transcribe automatically after recording | start a job when a recording stops or a file is added |
| Summarize with | Claude Code (default), Codex, Pi, OpenClaw or your own command; see *Other summarizers* above |
| Claude model, Model, Command | Claude Code's model, Haiku (fast, cheap) or Sonnet (more thorough); another tool's model (empty: its default); your own command line |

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

On a computer with a GPU (installed as above):

```sh
export PYSCRIBE_WORKER_TOKEN="a long random secret"   # bash, zsh
# PowerShell: $env:PYSCRIBE_WORKER_TOKEN = "a long random secret"
pyscribe-worker --host 0.0.0.0   # port 41738; --port and --data-dir change them
```

Use your own secret of at least 16 characters; the line above is a placeholder, and the worker
refuses a shorter one. Generate one in any shell with
`python -c "import secrets; print(secrets.token_urlsafe(32))"`. Windows asks whether to allow the
worker through the firewall when it starts on `0.0.0.0`.

The worker also separates the speakers, so it needs the Hugging Face token itself: on the worker,
accept the speaker model's terms (see First run), then log in once with `hf auth login` or set
`HF_TOKEN`. Without one, PyScribe refuses a job with *Separate speakers* before uploading it;
turn that setting off to transcribe without it. Run the same PyScribe version on both sides: if
they differ in a way that matters, PyScribe says which one to update.

In PyScribe, set **Transcribe on** to *Remote worker*, enter the URL (for example
`http://gpu-box:41738`) and the token, and **Save**. PyScribe uploads the tracks, follows the job,
fetches the transcript and deletes the job on the worker. The API is plain HTTP with a bearer
token: use it on a trusted network or behind a TLS proxy or VPN. The token is stored in plain text
in the settings file.

## Files

| What | Where (Windows · macOS · Linux) | Owner and lifecycle |
|---|---|---|
| Recordings | `<save folder>/<YYYY-MM-DD_HH-MM-SS>/`: `NN-mic-….flac` / `NN-system-….flac` per track (added file: `01-audio.<ext>`, the sound of a video: `01-audio.flac`), `recording.json`, `transcription.json`, `transcript.txt`, `transcript.json`, `notes.json` (title, summary, archived); `recognition.json` (the words recognized by a transcription that has not finished) | Written by PyScribe; deleted from the app or by you. After a crash the audio up to the crash is kept and the recording shows as *Interrupted*. `recognition.json` is written when a transcription has recognized the speech and is about to look for speakers; the next transcription with the same model and language starts from it, and it is deleted once a transcript is saved or the audio is deleted. |
| Saved notes | `YYYYMMDD - title.md` in a notes folder | Written by **Save as a file**, under a new name or over a note you agreed to replace; yours from then on: PyScribe never deletes them. |
| Settings | `%LOCALAPPDATA%\PyScribe\settings.json` · `~/Library/Application Support/PyScribe/` · `~/.config/PyScribe/` | Written on every change; delete to reset. |
| Instance locks | `settings.lock` next to the settings file; `.pyscribe.lock` in the save folder; `worker.lock` in the worker's data folder | Never written; the OS releases them when PyScribe or the worker exits, even after a crash, so a leftover file is harmless. |
| Log | `pyscribe.log` in `%LOCALAPPDATA%\PyScribe\Logs` · `~/Library/Logs/PyScribe` · `~/.local/state/PyScribe/log` | Written while PyScribe runs; kept to 1 MB plus three older files (`pyscribe.log.1` to `.3`). |
| Converted models | `%LOCALAPPDATA%\PyScribe\Cache\models` · `~/Library/Caches/PyScribe/models` · `~/.cache/PyScribe/models` | Written on first use of a preset that needs conversion; delete to convert again. |
| Downloaded models, Hugging Face token | `~/.cache/huggingface` | Managed by `huggingface_hub`. |
| Worker jobs | `worker` next to `models` in the cache folder above, on the worker (`--data-dir` changes it) | Deleted once the client fetched the result; finished jobs, and uploads that never completed, older than a day are purged when the worker starts and when the next job arrives. |
| Deleted recordings | `.deleting-…` folders in the save folder | A recording is renamed to this while its files are removed; one left by a crash is removed the next time PyScribe reads the folder. |

## Limitations

- **Mixed languages:** Whisper may skip passages not in the chosen language.
- **No headset:** the microphone also hears the speakers, so remote voices are in the mix twice
  with a slight delay. Recognition usually copes; a headset is cleaner.
- **Microphone indicator:** the level meters keep every microphone open, so the OS shows
  "microphone in use" while PyScribe runs. Nothing is stored unless you record. A Bluetooth
  headset whose microphone is open switches to its call profile, which sounds worse for music.
- **No live transcript:** transcription starts when the recording stops.
- **macOS and Linux** capture is tested in CI against virtual devices (BlackHole, PulseAudio null
  sinks); Windows also on real hardware.

## Troubleshooting

- **No GPU, or a CUDA error:** set **Device** to *Processor (CPU)*, or use a remote worker. If
  the computer has an NVIDIA GPU, PyTorch may be the CPU build (for example after a plain
  `pip install`, or an upgrade that lost the backend): run the install line again with
  `--reinstall` at the end.
- **The Apple GPU turned itself off:** a transcription failed on the Mac's GPU and succeeded on
  the processor. The settings show the error; turn it on again to retry, for example after an
  update of PyScribe.
- **"cuBLAS 12 ... not installed"** (or `cublas64_12.dll` / `libcublas.so.12` not found): run the
  install line again with `--reinstall` at the end.
- **"Setup needed" in the header:** speaker separation lacks its Hugging Face token; follow the
  steps there, or turn off *Separate speakers*.
- **macOS records silence or nothing:** allow *Microphone* and *Screen & System Audio Recording*
  for the app that started PyScribe (System Settings > Privacy & Security), then start PyScribe
  again.
- **Linux: the window does not open** ("Could not load the Qt platform plugin xcb"): install the
  Qt libraries (Debian and Ubuntu: `sudo apt install libxcb-cursor0 libxkbcommon-x11-0`), or use
  `pyscribe --mode browser`, which needs no Qt.
- **Linux lists no devices:** PyScribe needs a PulseAudio or PipeWire server (`pipewire-pulse`);
  `pactl info` must answer.

## Development

```sh
git clone https://github.com/tobiaswuerth/pyscribe.git
cd pyscribe
uv sync                  # CUDA PyTorch on Windows/Linux; CPU only: uv sync --no-group gpu --group cpu
uv run prek install      # git hooks: checks on commit, `nox -s push` before push
uv run nox               # the gate, before a commit: hooks, types per OS, tests in parallel at
                         # 100 % line and branch coverage, each test file alone, the built package
                         # (sessions: lint, types, tests, alone, package; run one with -s)
uv run nox -s push       # before a push: the gate and the lowest dependency versions from fresh
                         # clones of HEAD, on Windows and in WSL side by side (fresh, fresh-wsl)
uv run nox -s audio      # record from virtual devices (CI sets them up)
uv run nox -s models     # the model adapters on the CPU against the real ML libraries (0.8 GB)
uv run nox -s smoke      # end to end: real devices, GPU, CPU, remote worker, the app's flows
uv run nox -s bench -- --language en   # WER and speed of a language's presets
uv run nox -s properties # before a release: the property tests with fresh random examples
uv run nox -s audit      # known advisories at the locked, the lowest and the newest versions
uv run nox -s mutants -- "pyscribe.domain.search*"   # mutation tests of changed code (WSL on Windows)
```

CI runs the gate sessions as jobs (each test file alone and the lowest versions on every OS), the
tests on Windows, macOS and Linux and real recordings on macOS and Linux virtual devices, behind
one required check. The scripts of `smoke` and `bench` are in `hardware/`.
Merging to `main` publishes to PyPI and creates the GitHub release once the top `CHANGELOG.md`
section has a date (`## 2.1.0 - 2026-12-24`, not in the future); `unreleased` does nothing. Each
step runs only if it is still missing, so the next run on `main` finishes one that failed.
A weekly run (`uv run nox -s highest`) tests the newest allowed versions of every dependency.
Rules for contributions: [CONTRIBUTING.md](https://github.com/tobiaswuerth/pyscribe/blob/main/CONTRIBUTING.md).

Code layout (`src/pyscribe`; dependencies point down only, enforced by import-linter):

| Package | Responsibility |
|---|---|
| `app.py` | composition root, command line |
| `ui/` | `control/` (all behaviour, no UI toolkit: recording, runs, search, summaries, notes, settings), `view/` (the NiceGUI page and its parts), `native.py` (window) |
| `worker/` | the remote worker's HTTP API |
| `jobs/`, `audio/`, `summary/` | job queue and remote client; capture per OS, recorder, lanes, level meters, file import; summarizer commands (Claude Code, Codex, Pi, OpenClaw, your own) |
| `engine/`, `storage/` | decoding, ASR and diarization adapters in a killable process, Hugging Face access; run folders, settings, instance lock, atomic writes |
| `domain/` | pure logic: timeline, job states, model presets, transcript merge, notes, search, summarizer choice |

Torch, faster-whisper, pyannote and onnx-asr load only inside the engine process; a test checks
that the app loads none of them.

## License

MIT, see [LICENSE](https://github.com/tobiaswuerth/pyscribe/blob/main/LICENSE).
