# PyScribe

PyScribe records any mix of microphones and speakers (system audio) on Windows, then transcribes
the recording locally, with speakers separated. It is tuned for German and handles some Swiss
German.

- One window: every input and output device as a tile, each with a live level meter, so you can
  see which device carries sound before you record. Click a tile to record it: a red border and a
  pulsing dot show it is live.
- Record, pause, resume and stop. Each device is written to its own FLAC track, and all tracks stay
  aligned on one clock, even while a loopback device is silent.
- Each recording appears in a list with its transcription status. You can start or abort a
  transcription, read the transcript, and copy it to the clipboard.
- Transcription runs on the local GPU, the local CPU, or a remote PyScribe worker with a GPU.
- Existing audio and video files can be added and transcribed the same way.

## Setup

PyScribe uses [uv](https://docs.astral.sh/uv/) and Python 3.12.

```powershell
git clone https://github.com/tobiaswuerth/pyscribe.git
cd pyscribe
uv sync --extra gpu        # NVIDIA GPU (PyTorch CUDA 12.8); use --extra cpu on machines without one
```

Speaker separation uses [pyannote speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).
Its download is gated, so it needs two one-time steps:

1. Accept the model's terms on its Hugging Face page.
2. Run `hf auth login`, or set `HF_TOKEN`.

Models download on first use, about 2 to 4 GB per model.

## Use

```powershell
uv run pyscribe                  # desktop window
uv run pyscribe --mode browser   # same UI in the web browser
```

1. **Pick devices.** Click the microphone and speaker tiles you want to record. The selection is
   remembered between sessions.
2. **Record.** Use **Pause**/**Resume** as needed, then **Stop**. You can click tiles during a
   recording too: a device added late starts with silence, so its track still lines up.
3. **Transcribe.** With *Transcribe automatically after recording* on (the default), the job starts
   by itself. Otherwise press **Transcribe** on the recording. **Abort** stops a job immediately.
4. **Read the result.** Open **Transcript** on a finished recording and use **Copy to clipboard**.
   The text also sits next to the audio as `transcript.txt`, plus `transcript.json` with timestamps.

Transcript lines look like this:

```
[00:00:03] Speaker 1: Grüezi mitenand, wir beginnen mit dem Budget.
[00:00:09] Speaker 2: Danke. Ich habe zwei Fragen dazu.
[00:00:15] Speaker 3: Zuerst zu den Personalkosten ...
```

All tracks of a recording are mixed into one before transcription, so the models hear the
conversation as a whole. Voices are numbered in the order they first speak, whichever device
they came through. The separate track files stay next to the transcript.

### Transcription settings

| Setting | Meaning |
|---|---|
| Run on | *This PC - GPU*, *This PC - CPU*, or *Remote worker* |
| Model | see the table below |
| Separate speakers | diarize each track with pyannote |
| Max speakers per track | optional upper bound; empty means automatic |
| Transcribe automatically | start a job as soon as a recording stops or a file is added |

### Models

Measured with PyScribe's own pipeline (batched, with voice detection) on German FLEURS dev clips.
Text was normalised (case, punctuation, and ß counted as ss). The hardware was an RTX 4090 and an
i9-14900K, both shared with other work at the time.

| Preset | Model | WER | Speed | Notes |
|---|---|---|---|---|
| `german-turbo` (default) | [primeline/whisper-large-v3-turbo-german](https://huggingface.co/primeline/whisper-large-v3-turbo-german) | 3.95 % GPU; 2.8 % CPU* | 94x real time on the GPU, 2.9x on the CPU | Writes "ss" instead of "ß" (Swiss spelling) |
| `multilingual-large-v3` | OpenAI Whisper large-v3 | 4.26 % | 31x | Writes "ß"; any language |
| `swiss-german` | [matildecs/whisper-large-stt4sg](https://huggingface.co/matildecs/whisper-large-stt4sg) | 6.0 % on Standard German | 31x | Built for Swiss German dialect, written as Standard German; about 20 % WER is reported on dialect test sets |
| `parakeet-cpu` | NVIDIA Parakeet TDT 0.6B v3, int8 | 8.2 %* | 14x real time on the CPU | Fastest option for slow machines |

\* CPU rows used 30 clips; GPU rows used 100.

Notes on the table:

- **`german-turbo` is the best choice on the CPU too:** it is about three times faster than real
  time there.
- **Qwen3-ASR-1.7B was tested and not adopted.** It scored 4.10 % at 6.6x real time, so it was no
  more accurate than `german-turbo` and far slower, and its pinned dependencies conflict with this
  project.
- **Re-measuring:** run `uv run poe bench` (see `scripts/bench.py`).
- **Meetings will score worse than this for every model.** FLEURS is read speech.

### Remote worker

Run the worker on a machine with a GPU:

```powershell
uv sync --extra gpu
$env:PYSCRIBE_WORKER_TOKEN = "a long random secret"
uv run pyscribe-worker --host 0.0.0.0 --port 8765
```

Then, in the app's settings:

1. Set **Run on** to *Remote worker*.
2. Enter the URL (for example `http://gpu-box:8765`) and the token, then press **Save**.

PyScribe uploads the tracks, follows the progress, and deletes the job on the worker when it has
fetched the transcript. The API is plain HTTP with a bearer token, so use it only on a trusted
network or behind a TLS proxy or VPN.

## Files

| What | Where | Owner and lifecycle |
|---|---|---|
| Recordings | `<save folder>/<YYYY-MM-DD_HH-MM-SS>/` with one `NN-mic-…flac` / `NN-system-…flac` per track, `recording.json`, `transcription.json`, `transcript.txt`, `transcript.json` | Written by the app; yours to keep or delete. A crash mid-recording keeps the audio up to the crash, and the run shows as *Interrupted*. |
| Settings | `%LOCALAPPDATA%\PyScribe\settings.json` | Written by the app whenever a setting changes. Delete it to reset. |
| Converted models | `%LOCALAPPDATA%\PyScribe\Cache\models` | Written on first use of a preset that needs conversion. Delete it to force re-conversion. |
| Downloaded models | the Hugging Face cache (`~\.cache\huggingface`) | Managed by `huggingface_hub`. |
| Worker jobs | `%LOCALAPPDATA%\PyScribe\Cache\worker` (on the worker) | Deleted when the client fetches the result; finished jobs older than a day are purged. |

The save folder defaults to `Documents\PyScribe` and can be changed in the window.

## Known limitations

- **Mixed languages:** With German selected, Whisper may skip passages spoken in another
  language.
- **No headset:** Without a headset, the microphone also picks up the speakers, so the mix
  contains remote voices twice with a slight delay. Recognition usually copes, but a headset gives
  cleaner results.
- **Microphone indicator:** The level meters keep every microphone open while PyScribe runs, so
  Windows shows its "microphone in use" indicator the whole time. Nothing is stored unless you
  record.
- **Windows only for capture:** Recording uses WASAPI loopback, which exists only on Windows. The
  worker and the transcription engine also run on Linux.
- **No live transcript:** There is no live transcript while recording; transcription starts when
  the recording stops.

## Development

```powershell
uv sync --extra gpu
uv run poe check    # the gate: ruff format + lint, mypy --strict, import-linter, pytest
uv run poe smoke    # end to end with real devices, GPU, CPU, remote worker and the app server
uv run poe bench    # word error rate and speed of every model preset
```

Code layout (`src/pyscribe`, dependencies only point down; `import-linter` enforces it):

| Package | Responsibility |
|---|---|
| `app.py` | composition root, command line |
| `ui/` | `controller.py` (all behaviour, no toolkit) and `page.py` (NiceGUI view) |
| `worker/` | the remote worker's HTTP API |
| `jobs/` | job queue, local runner, remote client, wire protocol |
| `audio/` | WASAPI capture, the recorder, file import |
| `engine/` | decoding, ASR and diarization adapters, the pipeline, the killable engine process |
| `storage/` | run folders and settings, atomic writes |
| `domain/` | pure logic: timeline and silence padding, job states, transcript merge |

Heavy ML libraries (torch, faster-whisper, pyannote, onnx-asr) are imported only inside the engine
process. A test checks that starting the app loads none of them.
