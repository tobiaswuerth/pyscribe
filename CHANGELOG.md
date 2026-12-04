# Changelog

## 2.0.0 - unreleased

PyScribe is now a desktop app instead of a set of command-line scripts. Nothing from 1.x carries
over: recordings, settings and commands are new.

### Added

- A window with every microphone and speaker (system audio) as a tile with a live level meter.
  Tiles can be switched on and off during a recording; each device is recorded to its own FLAC
  track, all aligned on one clock.
- Record, pause, resume and stop, with a choice of save folder.
- A list of recordings with transcription status, start and abort, the transcript, and copy to
  the clipboard. Existing audio and video files can be added.
- Transcribe a recording again with another model, without changing the default.
- Delete the audio files of a transcribed recording (keeping the transcript), or a whole
  recording; both ask for confirmation.
- Transcription on this PC or on a remote PyScribe worker (`pyscribe-worker`, port 41738 by default), each on the GPU
  or the CPU, in German or English. Model presets for German (default), Swiss German,
  English and multilingual Whisper, plus fast CPU models, chosen by measured word error rate.
- Speaker separation with pyannote; voices are counted automatically and named Speaker 1, 2, ...
- Recovery after a crash: the audio up to the crash is kept and the recording shows as
  interrupted.
- Only one instance runs per settings file.
- Runs on Windows, macOS and Linux. On Linux, microphones and speakers are recorded through
  PulseAudio or PipeWire; on macOS (14.2 or later), microphones through Core Audio and speakers
  through Core Audio taps, which need the System Audio Recording permission.
- Published on PyPI as `pyscribe-app`; `pyscribe --version` and `pyscribe-worker --version`.
- Continuous integration on Windows, macOS and Linux: the gate with a branch-coverage floor, and
  real recordings from virtual audio devices on macOS and Linux. Git hooks via prek.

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
