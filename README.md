# PyScribe

PyScribe records any mix of microphones and speakers (system audio) on Windows and transcribes the
recording on this PC or a remote GPU worker, with speakers separated. It is tuned for German
(including some Swiss German) and English.

![PyScribe while recording a headset microphone and the speakers](docs/screenshot.png)

- Every input and output device is a tile with a live level meter, so you see which one carries
  sound before you record. Click tiles to choose what to record, also during a recording.
- Record, pause, resume and stop. Each device gets its own FLAC track, all aligned on one clock.
- Each recording is listed with its transcription status: start, abort, or redo it with another
  model, read and copy the transcript, delete the audio once transcribed, or delete the entry.
- Existing audio and video files can be added and transcribed the same way.
- Every setting is remembered between sessions.

## Setup

PyScribe uses [uv](https://docs.astral.sh/uv/) and Python 3.12.

```powershell
git clone https://github.com/tobiaswuerth/pyscribe.git
cd pyscribe
uv sync                    # NVIDIA GPU (PyTorch CUDA 12.8); without one: uv sync --no-group gpu --group cpu
```

With the CPU build, set **Device** to *Processor (CPU)* before the first transcription; the default
is the GPU.

Speaker separation uses [pyannote speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1),
whose download is gated: accept its terms on Hugging Face, then run `uv run hf auth login` (or set
`HF_TOKEN`). Models download on first use, 1 to 4 GB each.

## Use

```powershell
uv run pyscribe                             # desktop window
uv run pyscribe --mode browser              # in the web browser; file and folder pickers become text fields
uv run pyscribe --mode server --port 8080   # serve on localhost only
```

`--settings <file>` uses another settings file. One PyScribe runs per settings file; a second start
says so and exits.

1. **Pick devices.** Click the tiles to record. A device plugged in later appears after the refresh
   button next to the rows (while no recording runs).
2. **Record.** **Pause**/**Resume** as needed, then **Stop**. A device added mid-recording starts
   with silence, so its track still lines up. An unplugged device turns dashed red and the other
   tracks continue. If the save drive fills up, recording stops with a message; **Stop** keeps
   what was written.
3. **Transcribe.** With *Transcribe automatically* on (the default) the job starts by itself;
   otherwise press **Transcribe**. Its arrow picks another model for this recording only, also for
   **Transcribe again**. **Abort** stops a job at once (a remote job after its upload).
4. **Use the result.** Open **Transcript** and press **Copy to clipboard**. The ⋮ menu deletes the
   audio files of a transcribed recording (the transcript stays) or the whole recording; both ask
   first and cannot be undone.

All tracks are mixed into one before transcription, so the models hear the conversation as a
whole; voices are numbered by first appearance, whichever device they came through:

```
[00:00:03] Speaker 1: Grüezi mitenand, wir beginnen mit dem Budget.
[00:00:09] Speaker 2: Danke. Ich habe zwei Fragen dazu.
```

### Settings

| Setting | Meaning |
|---|---|
| Transcribe on | *This PC* or *Remote worker* |
| Device | *Graphics card (GPU)* or *Processor (CPU)* of the computer that transcribes; Parakeet models always use the CPU |
| Language | German or English; switching picks that language's default model |
| Model | the models for the chosen language, see below |
| Separate speakers | name voices Speaker 1, 2, … with pyannote, which counts them itself |
| Transcribe automatically | start a job when a recording stops or a file is added |

### Models

Word error rate (WER) and speed of PyScribe's own pipeline (batched, with voice detection) on
FLEURS dev clips, normalised for case and punctuation (and ß as ss). GPU rows: 100 clips on an
RTX 4090; CPU rows: 30 clips on an i9-14900K.

| Language | Preset | Model | WER | Speed (x real time) |
|---|---|---|---|---|
| German | `german-turbo` (default) | [primeline/whisper-large-v3-turbo-german](https://huggingface.co/primeline/whisper-large-v3-turbo-german) | 3.95 % GPU, 2.8 % CPU | 94 GPU, 2.9 CPU |
| German | `swiss-german` | [matildecs/whisper-large-stt4sg](https://huggingface.co/matildecs/whisper-large-stt4sg) | 6.0 % (Standard German) | 31 GPU |
| German | `parakeet-cpu` | NVIDIA Parakeet TDT 0.6B v3, int8 | 8.2 % | 14 CPU |
| English | `english-distil` (default) | [distil-whisper/distil-large-v3.5](https://huggingface.co/distil-whisper/distil-large-v3.5) | 4.24 % GPU, 6.7 % CPU | 107 GPU, 2.7 CPU |
| English | `english-parakeet` | NVIDIA Parakeet TDT 0.6B v2, int8 | 11.1 % | 12 CPU |
| both | `multilingual-large-v3` | OpenAI Whisper large-v3 | 4.26 % German, 4.10 % English | 31 GPU |

- `german-turbo` writes "ss" for "ß" (Swiss spelling). `swiss-german` writes dialect as Standard
  German; about 20 % WER is reported on dialect test sets.
- Parakeet is the fast option for slow PCs and always runs on the CPU. `english-parakeet` writes
  numbers as words and keeps filler words, which FLEURS counts as errors.
- Tested and not adopted: Qwen3-ASR-1.7B (German 4.10 % at 6.6x, conflicting dependencies),
  Whisper large-v3-turbo for English (4.44 %, slower than Distil), Parakeet v3 for English (14 %).
- FLEURS is read speech; meetings score worse with every model. Re-measure with
  `uv run nox -s bench -- --language en`.

### Remote worker

On a machine with a GPU:

```powershell
uv sync
$env:PYSCRIBE_WORKER_TOKEN = "a long random secret"
uv run pyscribe-worker --host 0.0.0.0   # port 41738; change it with --port
```

In the app, set **Transcribe on** to *Remote worker*, enter the URL (for example
`http://gpu-box:41738`) and the token, and press **Save**. The worker transcribes on the **Device**
chosen in the app. PyScribe uploads the tracks, follows the job, and deletes it on the worker
after fetching the transcript. The API is plain HTTP with a bearer token: use it on a
trusted network or behind a TLS proxy or VPN. The app keeps the token in plain text in its
settings file.

## Files

| What | Where | Owner and lifecycle |
|---|---|---|
| Recordings | `<save folder>/<YYYY-MM-DD_HH-MM-SS>/`: one `NN-mic-…flac` / `NN-system-…flac` per track (an added file: `01-audio.<ext>`), `recording.json`, `transcription.json`, `transcript.txt`, `transcript.json` | Written by the app; deleted from its ⋮ menu or by you. After a crash the audio up to the crash is kept and the recording shows as *Interrupted*. |
| Settings | `%LOCALAPPDATA%\PyScribe\settings.json` | Written on every settings change. Delete it to reset. |
| Instance lock | `settings.lock` next to the settings file | Created at start, never written; Windows releases it when PyScribe exits, even after a crash. |
| Converted models | `%LOCALAPPDATA%\PyScribe\Cache\models` | Written on first use of a preset that needs conversion. Delete it to convert again. |
| Downloaded models | Hugging Face cache (`~\.cache\huggingface`) | Managed by `huggingface_hub`. |
| Worker jobs | `%LOCALAPPDATA%\PyScribe\Cache\worker` on the worker | Deleted when the client fetched the result; finished jobs older than a day are purged when the next job arrives. |

The save folder defaults to `Documents\PyScribe`.

## Known limitations

- **Mixed languages:** Whisper may skip passages that are not in the chosen language.
- **No headset:** the microphone also picks up the speakers, so remote voices are in the mix twice
  with a slight delay. Recognition usually copes; a headset is cleaner.
- **Microphone indicator:** the level meters keep every microphone open, so Windows shows
  "microphone in use" while PyScribe runs. Nothing is stored unless you record.
- **Windows only:** capture uses WASAPI loopback. The worker and engine are written to be
  portable but are tested on Windows only.
- **No live transcript:** transcription starts when the recording stops.

## Development

```powershell
uv sync
uv run prek install      # git hooks: checks on commit, the whole gate before push
uv run nox               # the gate: hooks, types per OS, tests at 100 % coverage, each test
                         # file alone, lowest dependency versions, the built package
uv run nox -s fresh      # the gate from a fresh clone (fresh-wsl: the same in WSL)
uv run nox -s smoke      # end to end: real devices, GPU, CPU, English, remote worker, app server
uv run nox -s bench      # WER and speed of the presets of a language
```

Code layout (`src/pyscribe`; dependencies only point down, enforced by import-linter):

| Package | Responsibility |
|---|---|
| `app.py` | composition root, command line |
| `ui/` | `controller.py` (all behaviour, no toolkit) and `page.py` (NiceGUI view) |
| `worker/` | the remote worker's HTTP API |
| `jobs/` | job queue, local runner, remote client, wire protocol |
| `audio/` | WASAPI capture, recorder, level meters, file import |
| `engine/` | decoding, ASR and diarization adapters, pipeline, killable engine process |
| `storage/` | run folders, settings, instance lock, atomic writes |
| `domain/` | pure logic: timeline, job states, model presets, transcript merge |

Torch, faster-whisper, pyannote and onnx-asr are imported only inside the engine process; a test
checks that the app loads none of them.
