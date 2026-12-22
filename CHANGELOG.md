# Changelog

## 3.3.1 - 2026-12-22

- PyScribe asks again after an hour when it could not find out whether there is a new version, as on
  a computer that was offline when it started. It waited a whole day.
- Without a connection, a model of which only a part was downloaded says that the rest needs one.
  It showed a technical message, or a Whisper model was converted without its vocabulary and
  kept that way.
- **Summarize** for several recordings no longer writes the summary of a recording a second time when
  its automatic summary was finished while it waited for its turn. The second one replaced the
  first and cost another call.
- A device whose audio system answers with an error while it records counts as lost and is opened
  again. The error ended the whole recording ("Recording stopped unexpectedly").
- On macOS two speakers with the same name are listed as two devices. They were one entry twice, and
  ticking one ticked both. Recording one of them still needs a name of its own, and the message
  says where to give it one (Audio MIDI Setup).

## 3.3.0 - 2026-12-22

- The arrow beside **Transcribe** picks another model for this one recording, of any language: an
  English meeting is transcribed (and summarized) in English while German stays the default.
  **Transcribe again** lists the models of every language too, not only of the one set (#126).
- The audio editor shows its wave at once, also for a long recording on a slow computer. The wave
  is read in the background as soon as a recording stops or a file is added, once for the player
  and the editor, and kept in the recording's folder (`waveform.json`) until the audio is deleted.
  A recording made before gets its wave the first time it is opened (#127). Closing the editor
  while the wave is still being read no longer writes a warning to the log.
- Parakeet works again in a fresh install: onnx-asr 0.13 takes the batch size elsewhere, and every
  Parakeet transcription failed with it. PyScribe now needs 0.13 and stays below 0.14 (#130).
- Aborting a transcription on a remote worker writes one line to the log instead of two
  tracebacks, and an upload that fails is logged once (#128).
- A status request that meets a connection the worker has just closed is sent again at once: it
  no longer counts as an outage, and a request that fails (for the status, to abort a job or to
  delete one) is one line in the log, not sixty (#129).
- Deleting a recording no longer waits while its audio is being read for the player; the reading
  stops instead. Closing PyScribe stops it too.
- An added file whose audio holds samples that are no number (a damaged float WAV) is transcribed
  and played with silence there, a video with such samples can be added, and a file in an unknown
  audio format is refused with a message.
- Notes that could not be saved (too long, or a full disk) stay in their field until they are:
  looking at another tab or recording dropped them. A chat pasted there that is too long is refused
  with a message; the field silently cut off its end.
- A finished summary is not lost any more when a program that PyScribe did not start holds the
  summarizer's output open: PyScribe waited 10 s for the output to end, then refused the answer
  ("something it started kept its answer open"). It now takes all there is once the tool ended.
- On macOS a finished summary is not lost when what the summarizer started ends in the same moment:
  the system refuses to end what has ended already, and PyScribe took that for a failure.
- Leaving out a part of a recording while another program holds its `transcript.txt` changes
  nothing: PyScribe said that it had failed, but the part was gone from the transcript and still
  stood in that file.
- A summary that holds a very long line of unpaired `*` or `_` no longer freezes PyScribe when its
  text is copied or saved as a text file, and one nested too deep to format is shown as written
  instead of as an empty tab.
- Half an emoji in a title or in a summarizer's answer no longer loses the title or the finished
  summary with a technical message: it is saved as "?", as in the notes of a recording.
- On Linux an audio file whose name is not UTF-8, such as one from an old archive, can be added,
  and what is said about such a file reaches the window and the log.
- A notes folder that is a link, such as one left behind when a vault moved, can be taken off the
  list in the settings, and saving a note in it no longer lists the folder twice.
- A Markdown note whose properties were edited in Obsidian, which drops the quotes PyScribe writes,
  is still known as its recording's: saving it again offers to replace it instead of adding "(2)".
- Choosing the recordings folder already in use through a link is no longer refused as used by
  another PyScribe.
- A recording cut off by a crash whose files cannot be written, for example read-only ones, no
  longer keeps PyScribe from starting: the others are recovered, and the next start tries it again.
- One recording whose stored date is damaged (a year before 1970 or after 2999) is listed as
  unreadable, with the reason; on Windows it kept the whole window from drawing.
- With an `SSL_CERT_FILE` that names a missing file, the look for updates says nothing instead of
  logging a traceback, and a remote worker's error names the setting to correct.
- The lists in the settings have names for screen readers, as the other fields do, whatever opens
  a menu says so, and *Replace* beside the stored Hugging Face token can be pressed with the space
  bar too.
- A summary written automatically in place of an earlier one is shown while it is being written; only
  a recording's first one was, and the list of recordings missed that one at times.
- Selecting thousands of recordings at once no longer freezes the window for a moment.
- A summary written by hand while the automatic one of the same recording waits for its turn is
  kept: the automatic one replaced it. And one whose turn comes while its recording is transcribed
  again no longer leaves a message about a transcription to wait for.
- **Summarize** for several recordings says so when their summaries are being written already; it
  reported "Summarized 0 recordings". It goes past a recording that was deleted meanwhile, where it
  stopped, and whatever is asked of a deleted recording says that it was deleted.
- Opening a window, or folding a panel, no longer writes the settings again for each panel it
  shows: with a slow disk the window waited for them.
- A search for a pasted paragraph takes a moment, not seconds, over hundreds of recordings.
- An audio file that nothing can be decoded of (all of it damaged, or with more channels than can
  be mixed) is refused when it is added, not when it is transcribed.
- `pyscribe-worker --host` takes IPv6 addresses such as `::1`; it called their port not available.
  On Linux and macOS a worker restarted at once gets its port back. A `--port` that is no number,
  such as `²`, is answered with what to type.
- A worker URL that cannot be one (`http://`, a port that is no number, a user name in it, `..`) is
  refused in the settings; it was saved, and the next transcription failed with a traceback.
- "Keep editing" in the audio editor brings its Save button back; the question whether to discard
  the changes stayed, so they could no longer be saved.
- "Check for updates" shows what is saved again when the settings file cannot be written, as the
  other switches do.
- A drag in the audio editor that the system cancels, as with a pen or a touch, ends there; the
  selection went on following the pointer.
- Your own summary command may quote just a part of its program's path on Windows, as in
  `C:\"Program Files"\tool.exe`; it was refused, or not found.
- Notes that a model wraps in a code fence, or gives as JSON, are read also when it writes a
  sentence before or after them; the fence and the last sentence used to end up in the note.
- A worker started with blanks around its token, as `set PYSCRIBE_WORKER_TOKEN=… && pyscribe-worker`
  leaves one, no longer refuses every app, and a token that no app can send (umlauts, line breaks)
  is refused at its start.
- A misspelled word also finds a recording by its title while its transcript cannot be read.
- Adding audio and video files works without warnings on PyAV 19.1, which renamed what PyScribe
  read of a stream.

### Project

- A version is published only once the tests and the real models passed at the newest versions of
  all dependencies, which is what a fresh install gets: 3.2.1 went out while that weekly run was
  red.
- The coverage floor of 100 % holds for `noxfile.py` and the scripts in `hardware/` too (#82).
- A setting of a check that the gate does not know, and a configuration file its tools read before
  `pyproject.toml`, fail the gate: an `exclude` or a `complexipy.toml` could switch a check off.
  A skipped test and a warning filter on a test count as suppressions now, which need a reason,
  and a list that a function fills but never reads fails too.
- PyScribe needs transformers 5.25: older 5.x versions have a flaw in `transformers serve`
  (GHSA-p9cj-vqc4-6qf6), which PyScribe does not use.
- Dependency updates: av 19.1.0, onnx-asr 0.13.0, docutils 0.23.1, hypothesis 6.170.37.

## 3.2.1 - 2026-12-18

- Closing PyScribe while a summary runs says so (*PyScribe is closing*), also when the summarizer
  timed out, answered too much or left something holding its answer open at that moment.
- A summarizer that leaves a process holding its answer open no longer keeps two threads waiting
  in PyScribe until that process ends: they stop once the answer is refused, and the wait for the
  answer is one limit for both of its streams, not one each.

## 3.2.0 - 2026-12-17

- Parts of a recording can be excluded: the pen beside the player's speed opens an audio editor.
  Drag across its wave (or click, then Shift-click) to select a part, move its edges with the
  mouse or the arrow keys, and **Include** or **Exclude** it; a double-click clears the selection.
  The overview below the wave zooms and scrolls (so do the wheel and Ctrl+wheel), a selection
  plays in a loop, and excluded parts are skipped on request. Nothing changes until **Save**. The
  audio stays whole on disk; the window's player shows the excluded parts striped and jumps over
  them, their lines leave the transcript, the search, the summary and the export, and a
  transcription (also on a worker) hears them as silence. Times stay those of the recording (#113).
- **Export > Save audio…** saves a recording's audio as one MP3 in a folder you pick, named like
  its note: its tracks mixed, at the quality of the best one, without the excluded parts. A notice
  with a spinner shows while it saves.
- Colours have one meaning each, across the app: blue for what can be done next, a selection and
  what is on; green for steps done and for sound kept or recorded (waves, the level of a chosen
  device); red for what removes something, for recording and for excluded parts; orange for
  warnings. Excluded parts are also striped, so they show without colour. Only the step up next
  is blue; later steps that can be done wait in grey. While a recording runs, its devices, their
  meters and ticks turn red, and **Stop** has a red ring. The audio step's button reads **Delete**,
  in red without a background, and every question that deletes something has a title and says
  what goes. A button's arrow sits closer to its label, and the speed button keeps its width.
- **Summarize again** shows the step running, as the first summary does; it showed as done.
- An empty list of speakers no longer points to the microphone setting: on Windows nothing needs
  allowing, and on a Mac it names *Screen & System Audio Recording*.
- The side panels' toggles show a window with its panel marked, on the panel's side (#120).
- A newer PyScribe on PyPI is shown above **Settings**, with how to update and a link to what is
  new; the x hides it until the next version. PyPI is asked once a day for the version number
  alone, in the background; **Check for updates** in Settings turns this off (#118).
- A summarizer whose answer is still being read when it ends is reported as such; its answer was
  taken as empty before.
- A recording has a Notes tab beside Summary and Transcript, from the moment it starts: a field
  that fills the page, to type your own notes or paste a chat from the meeting. The summary takes
  them into account: they go to the summarizer as data after the transcript, as Settings says.
  They stay with the recording, in `notes.json`, and are not part of the exported note (#116).
- Aborting a transcription or closing PyScribe while the engine sends a long message no longer
  breaks the job that was following it: the engine is ended between two messages, and a message
  an engine leaves unfinished counts as its end.
- A recording whose stored length is no time (`NaN`, `Infinity` or below 0, as only an edit by hand
  can write) is reported as damaged, as any damaged recording is; it broke the audio editor.

## 3.1.3 - 2026-12-17

- While it records, the record step counts the time; it stayed at 0:00 (#112).
- Opening a side panel by hand leaves the other one open, also in a window too narrow for both
  beside the five steps: the step row then scrolls sideways in its card, until the window's width
  changes. Step columns of 120 px let a 1280-px window hold both panels at their usual widths
  (#111).
- The search box keeps its text and its placeholder off the edges of its box (#110).
- Warnings from libraries reach `pyscribe.log` with their time, and every line names its process.
  The transcription engine passes its warnings and errors to the app, which writes them with the
  time they happened and the process `pyscribe-engine`: its own warnings (an unreadable track,
  damaged audio) only reached the console before.

## 3.1.2 - 2026-12-17

- PyScribe needs NiceGUI 4.2, which reads every message from the window with meteorjson, a
  patched fork of orjson: orjson 3.13.0, the newest, has four known flaws that no release fixes
  (PYSEC-2026-4403 to 4406). NiceGUI 4.2 also stops audio and image elements whose file names
  need URL encoding from leaving a route behind on every page load. `nox -s audit` passes again,
  at the locked, the lowest and the newest versions.
- The audit session may accept an advisory only until a release fixes it (`--ignore-until-fixed`);
  a test refuses a plain `--ignore`.
- Dependabot proposes uv-build on its own: its update fails until CI's setup-uv pins follow, and
  among the other dependencies it held them all up. CI installs uv 0.13.13.
- Dependency updates: check-jsonschema 0.40 for the hooks, and eleven locked packages.

## 3.1.1 - 2026-12-17

- The window no longer outlives PyScribe: when PyScribe was killed or crashed, the window's own
  process ran on for hours, holding the log file open; it now ends with PyScribe (#89).
- A transcription that fails is written to `pyscribe.log`, with where in the engine it failed, so
  a bug report carries it (#87).
- A missing or damaged cuBLAS says what to do without "RuntimeError:" before it, and names the
  library that could not be loaded (#88).
- Turning *Summarize automatically* off stops the automatic summaries still waiting; a recording
  transcribed again while its summary waits is summarized once (#90).
- Cancelling a transcription that a restart was following again on the remote worker ends it on
  the worker too, instead of letting it run until the next start (#91).
- Closing PyScribe stops its automatic summaries and audio cleanup before it lets go of the
  recordings folder (#92).
- A summary is no longer lost when Windows holds a file of its temporary folder (a virus scanner);
  a custom command given as a relative path (`./summarize.sh`) is found from PyScribe's working
  folder on macOS and Linux, and the settings say it talks UTF-8 (#93).
- Transcribing a long recording needs less memory: a track is decoded into one array instead of
  pieces joined at the end, and mixing keeps the mix and one track only. A model that fails to
  move to the GPU no longer stays half on it; the Apple GPU's cache is given back after speaker
  separation (#94). A file whose header claims far more audio than the file can hold no longer
  makes PyScribe reserve memory for it.
- Assigning the words to the speakers no longer slows down a hundredfold when one speaker turn is
  long (a half-hour talk, or music the speaker separation takes for a voice): a two-hour meeting
  with a 30-minute turn took 43 s for this step, now 0.3 s (#102).
- A damaged track that the decoder gives up on is skipped like any unreadable track, so the other
  tracks of the recording are still transcribed; an import of such a file says it cannot be read
  (#101).
- Copying when the window does not answer says it could not be copied; a title that could not be
  saved stays typed for another try; the recordings list rebuilds faster with a search that
  matches many recordings (#95).
- The worker's message about a missing Hugging Face token gives
  `uvx --from huggingface_hub hf auth login`, since uv installs no `hf` command; the README
  corrects the search's typo rule, the characters of a model name and lists every file PyScribe
  creates (#100).

### Project

- Tests: a join or a wait that runs out dumps every thread's stack and names what it waited for;
  a fake that waits in vain fails its test even where the code under test catches errors; engine
  test targets hang for 60 s, not 600; test workers close their engines; a test that leaves a
  process running fails, and a check finds a fake that waits for its test any other way; weak
  tests made strict (#96, #97).
- Gate checks find unbounded `concurrent.futures` and `asyncio` waits (aliases included), refuse a
  checked folder that does not exist, accept a mypy setting only when it tightens the check,
  refuse configuration files the tools would read before `pyproject.toml`, and require the icons
  in the wheel (#98).
- Dependabot leaves nvidia-cublas-cu12 and the capped opentelemetry-api alone, so its weekly uv
  updates run again (#99).
- CONTRIBUTING names the upgrade fixtures a release needs and that `nox -s mutants` does not work
  on this code yet.

## 3.1.0 - 2026-12-16

- Speaker separation no longer prints pyannote's TF32 warning: PyScribe now turns TF32 off itself
  before pyannote runs, as pyannote does, so the results stay as accurate as before (#79).
- Windows: transcriptions on an NVIDIA GPU no longer log "triton not found": PyScribe installs
  triton-windows, the community build of Triton that torch's CUDA build looks for (#78).
- Delete audio is the last step again: Record, Transcribe, Summarize, Export, Delete audio, so the
  audio goes once transcript, summary and note look right. The settings follow the same order.
- Delete audio automatically offers *After the summary* and *After the export* (once the note is
  saved) besides *After the transcription* and the days (#80).
- The window opens as it was left: at its size, or maximized (#76). The first time it opens at
  1360 × 900, wide enough for both side panels, which 1280 × 900 folded; a window larger than the
  screen's free area is fitted to it (#77).
- The second transcription and the ones after it start sooner: the engine keeps running between
  transcriptions with its models in memory, a few GB of RAM. Only the model at work is on the
  GPU: Whisper while it transcribes, the speaker model while it separates speakers, so a
  transcription needs the GPU memory of the larger model, not of both, and between transcriptions
  the GPU holds only CUDA's own few hundred MB. Abort, or a transcription that fails, still ends
  the engine at once (#81).
- Deleting a recording while its summary is being written is refused, instead of losing the
  summary once it is done.
- A note whose saving cannot be recorded in the recording is not written, so the next save does
  not leave a second file named "… (2)".
- Saving the notes of several recordings into a folder whose name holds `{` or `}` works and says
  so; *Summarize* on several recordings counts only the summaries it wrote.
- An automatic summary or audio cleanup that fails unexpectedly no longer stops them until the
  next start; the summary's failure is shown on its recording, and both go to the log.
- On a Mac, changing a transcription setting while a transcription on the GPU fails no longer
  turns the GPU back on.
- The recordings list no longer fails to load when a recording is deleted at the same moment.
- Whisper leaves the GPU also after a recording without sound. Abort ends the wait for a remote
  worker's next status at once, and a worker forgets a job whose files were deleted.
- Leaving a settings field without changing it no longer redraws the settings, which could swallow
  the click that followed. Adding a device that is being recorded already no longer reports a
  disk that does not answer.
- A recording whose `recording.json` names one of its own files (such as `transcript.json`), a
  Windows device (such as `CON`) or a name not every system can store as a track file is refused
  as damaged, so *Delete audio* never deletes anything but audio. The transcript file is written
  before `transcript.json`, which marks it complete.

## 3.0.0 - 2026-12-16

- Breaking: Delete audio automatically no longer offers "After the summary"; it offers "After the
  transcription" instead, and a setting of "After the summary" is turned into it. The audio of
  recordings that are transcribed but not summarized is then deleted at the next check. PyScribe 2
  reads the new setting as Never.
- A new, calmer window. The recordings on the left, the Recorder on the right, both resizable and
  foldable to a narrow rail; their widths and whether they are open are kept for the next start.
  No header bar: the Record button sits above the microphones and system audio it records.
- Each recording shows its way through five steps, Record, Transcribe, Delete audio, Summarize and
  Export, as a line of dots: green when done, blue when it can be done now or runs, red when it
  failed or records, grey until it can be done. The list shows the same dots in small, at once
  when a transcription or a summary starts, and a running transcription's percentage. A right
  click on a recording in the list opens its menu (show in folder, archive, delete).
- One button per step, and only where it makes sense: a step with several actions opens a menu
  (Copy transcript, Transcribe again with another model, whose models open on hover; Copy
  summary, Summarize again; Copy or save the note). A failed transcription keeps its name, in red,
  and says why below.
- Notes can be copied or saved as plain text too (code in a summary stays as written), and a
  recording remembers where and when its note was saved; once its summary or transcript changes,
  Export is up next again. A text note, like a Markdown one, never replaces another recording's
  note or a file of your own of that name: it is saved as `YYYYMMDD - title (2).txt`. Delete audio
  says when the rule will delete the audio, such as "Automatic in 5 days".
- A waveform player: click the wave to play from there, at 1, 1.5 or 2 times the speed. It plays
  on while the recording is renamed, summarized or its note saved.
- Summary and transcript are two tabs; a summary just written opens its tab, and an empty
  transcript says so. In the window, transcript times read 1:05 instead of 00:01:05 (notes keep
  00:01:05).
- A window too narrow for the five steps folds the recordings, then the Recorder, and opens them
  again, the Recorder first, once there is room. Every level meter is blue; a ticked device is
  tinted. Save notes for several recordings asks which notes folder.
- The settings open in the main area instead of a dialog, as five numbered steps in the order a
  recording goes through them; explanations moved into "?" tips. The Claude model is a text field
  (haiku by default) like the other tools' models, so a new model id needs no update; Codex starts
  with a model of its own. Renamed: Save folder is now Recordings folder, Claude model is Model,
  and the two automatic switches read Transcribe automatically and Summarize automatically.
- The list is read again whenever the window comes to the front, instead of with a Reload button.
- A summary and a new transcription of one recording wait for each other, so a summary is always
  written from the transcript the recording keeps.
- Fixed: two notes of one name saved at the same moment no longer overwrite each other; a folder
  picked with Other folder... is listed only once a note is saved in it; summarizing several
  recordings goes on past one whose automatic summary is being written; Pause is off once a
  recording has stopped on an error; a title, archiving, summary or saved note changed at the same
  moment as another no longer drops the other change; the player's clock follows the playback.

## 2.8.0 - 2026-12-14

- Listen to a recording: one player plays all its tracks mixed into one stream, while its audio is
  kept. The mix is made when it first plays and held in memory only.
- macOS: PyScribe asks for the microphone permission when its window opens, as a phone app does.
  Once it was refused, the microphones pane names the app to allow and opens the right page of
  System Settings.
- A click on the recordings folder opens it in Explorer, Finder or the file manager.
- Only **Start recording** shows until a recording runs; then its clock (with a pulsing dot while
  it records, a still one while paused), **Pause** and **Stop** take its place.
- A warning about the recording, such as a disk that does not answer, now shows above the
  recording for as long as its cause lasts, and goes away by itself.

## 2.7.0 - 2026-12-14

- Delete audio automatically (settings: never, the default; after the summary; after 1, 7 or 30
  days): the audio of a recording goes, its transcript and notes stay. Only a recording with a
  transcript that can be read loses its audio, never one that is only recorded, being recorded or
  being transcribed, or whose last transcription failed or was stopped. The rule also applies to
  the recordings already there, after asking how many it deletes at once. PyScribe looks when it
  starts, every hour and after each change.
- Summarize automatically after transcribing (settings, off by default): each transcription that
  ends well is summarized without a click, also one run again, whose new summary replaces the old.
  The recording shows its summary being written, and a summary that fails says why on the
  recording until one is written.
- The settings show a long notes folder in full, wrapped onto further lines, instead of cutting
  it off with "...": folders whose paths differ only at the end can be told apart.

## 2.6.1 - 2026-12-11

- A transcription that a remote worker went on with while PyScribe was closed (a crash, or an
  outage of the connection) is no longer lost. When PyScribe starts, or the save folder changes,
  it follows such a job on the worker set in the settings again: a finished transcript is fetched
  and saved, a job still running shows its progress. A job the worker no longer has fails once,
  saying so. A worker that cannot be reached at that point is given 10 seconds per such job, not
  2 minutes, and asked again at the next start.
- A job whose transcript this PyScribe cannot fetch (a newer worker, a token the worker refuses)
  now stays on the worker, to be fetched once that is fixed, instead of being deleted.
- Without an internet connection, a speech or speaker model that is not downloaded yet fails with
  one message that names the model and says to connect once; the speaker model no longer asks
  for a Hugging Face token first, and the speech model no longer shows Hugging Face's own error.
  This holds for parts that a library fetches itself and for a model only partly downloaded.
- A converted speech model that a virus scanner or indexer holds for a moment is moved into place
  once it is free (for up to about 10 seconds), instead of failing the transcription. A model
  folder left behind without its model no longer blocks the conversion.
- While a recording's disk does not answer (a network drive, a sleeping USB disk), the window no
  longer freezes: it shows the recording's last state and that saving waits for the disk.
- Downloading a model no longer starts a progress thread of its own each time, which with the
  oldest supported tqdm could hang the download.

## 2.6.0 - 2026-12-11

- A transcription stopped or failed while it looked for speakers keeps the words it had
  recognized. The next transcription of the recording with the same model and language starts
  from them and goes straight to finding speakers, instead of recognizing the speech again
  (4.5 minutes on the processor: 34 s instead of about 60 s). The words are kept in the
  recording's folder as `recognition.json` until a transcript is saved or the audio is deleted,
  and are used only while the audio files are unchanged.

## 2.5.0 - 2026-12-11

- Finding speakers takes about a third of the time on the processor: the speaker embeddings of
  each 10 s window come from one pass of the network for all its speakers, where pyannote made
  one pass per speaker, with the same result (8.4 minutes of audio: 41 s instead of 119 s). The
  "degrees of freedom" warning that pyannote's model check printed into the console is gone.
- The list shows what a transcription is doing: starting, downloading or loading a model,
  transcribing, finding speakers, each with how far it is. The details add the time the stage has
  left ("Finding speakers · 60 % · about 2 min left"). Speaker finding moves on to 100 %
  instead of stopping at 85 %. A remote worker of this version reports the same; an older one as
  before.
- A model that is not yet on the computer shows its download as a stage of its own, with how far
  it is and its time left, and a model to convert its conversion. Only the files the model's
  library loads are downloaded, and a model already downloaded costs no request.
- PyScribe has an icon of its own, in its window, the taskbar (Windows groups it apart from
  Python) and a browser tab.

### Project

- Dependency updates: transformers 5.25.1, opentelemetry-api 1.45.3, rapidfuzz 3.14.7,
  mutmut 3.10.0, and uv_build and the uv of CI 0.13.12.
- The files 2.4.0 stores are kept for the upgrade tests.

## 2.4.0 - 2026-12-10

- On a Mac with Apple Silicon, the Whisper models and speaker separation run on the Mac's GPU
  (Metal) instead of its processor: *Transcribe on the Apple GPU* in the settings, on by default
  and experimental. A transcription that fails on the GPU runs again on the processor; if it
  succeeds there, the setting turns itself off and the settings show the error. Parakeet stays on
  the processor, where it is fastest. Remote workers are not affected.

### Project

- A test that runs a whole inner pytest session waits up to 60 s for it (a test limit of 90 s)
  instead of the 20 s meant for single events: such a session starts several Python processes,
  and a busy machine slowed one from 5 s past 20 s. A check keeps the longer wait to those runs.
- The UI tests' page may take as long to build as any other wait of the tests, instead of
  NiceGUI's 3 s on the real clock.

## 2.3.3 - 2026-12-10

- One odd recording no longer keeps the whole list from loading: a folder whose name no clock
  gave (`2026-02-30_10-00-00`, or a date before 1970 on Windows) with a `recording.json` that
  cannot be read, or a `recording.json` whose start lies at the edge of time (year 1 or 9999),
  is listed last.
- Settings from a newer PyScribe keep what this version understands. An unknown model falls back
  to the default model of the chosen language, an unknown language to the first one the model
  speaks, and an unknown device to this computer's default; before, the device, the language and
  speaker separation were all reset, so a computer without an NVIDIA GPU then tried CUDA. A model
  that cannot take the chosen language is replaced by that language's default model. A setting
  that is not text where text belongs is reported as a broken settings file instead of ending the
  start with a crash.
- A save folder that cannot be used when PyScribe starts (on a drive that is not plugged in, say)
  ends the start with a message that names the folder and says what to do, not a traceback.
  So does a save folder whose name holds a NUL, and `--settings` that names no file (`.` or a
  drive) or holds a NUL is an argument error. "Already running" is said only when another
  PyScribe holds the lock; any other failure to take it names the lock file.
- A recording whose start fails at any step leaves no folder behind and reports the start's own
  error: also when the clock could not be read, when a track's file stayed open, when a device
  did not let go while the start was undone, or when its background thread could not start (that
  left a recording that could not be stopped).
- Starting a recording at the very moment another one was stopped could keep the stopped one's
  background thread running for good.
- An audio driver's NaN samples are recorded as silence, and infinite ones or ones far past full
  scale as full scale. One such sample made a whole block NaN on devices with more than two
  channels, and NaN reached the audio file. The mix of many channels at full scale no longer
  comes out a rounding step louder than full scale.
- A Parakeet segment that comes with tokens but no times (or times but no tokens) no longer ends
  the transcription with an error; its words are spread over the segment. Whatever times the
  model gives, each word lies within its segment and the audio and starts no earlier than the
  one before; a time that is not a number made a transcript that could not be read back.
- An imported file's track keeps the letters and digits of its extension only, at most 16, so a
  file whose extension ends in a space or holds a `?`, or runs to hundreds of characters, can
  still be transcribed on a remote worker.
- A size just under the next unit is shown in that unit: 999,950 bytes read 1.0 MB, not
  1000.0 kB.
- A recording track whose last frame cannot be written (a full or removed drive) still lets go of
  its file.
- Ending a summary on Windows also waits for a process of which Windows cannot tell whether it
  belongs to the summary, instead of leaving it to hold the summary's folder. When Windows cannot
  put a summarizer into its job, the job is closed and the program ended, whatever the error. A
  summarizer whose output could not be read because a thread could not start is ended too.
- A progress that is not a number (NaN) is shown and saved as 0 %, instead of making the job's
  status file unreadable.

### Remote worker

- A transcript the worker can no longer read (missing or damaged) is reported as such ("transcribe
  again", HTTP 410) instead of as a worker unreachable for two minutes. A transcript in a form
  this PyScribe does not understand says which side to update, as a status already did, instead
  of showing the raw validation error.
- Track names that some system cannot store are refused: a trailing dot or space, an NTFS stream
  (`a.flac::$DATA`), a device name (`NUL.flac`, `COM0`, `COM¹`, `CONIN$`), the characters Windows
  forbids, a name of more than 255 bytes in UTF-8 or with a lone surrogate, and names that differ
  only in case or in the form of their accents (compared as Unicode's canonical caseless match).
  A worker on Windows wrote such a track over the job's own files, over another track, or to no
  file at all; a name too long for the file system failed with HTTP 500.
- A finished job whose status has no usable finish time (an unreadable status file, none at all,
  one without a time zone, or one from a clock that was ahead) is deleted a day after its folder
  last changed. An unreadable status kept a job for good, since every start of the worker reset
  its clock, and a finish time without a time zone kept the worker from starting.

### Project

- The tests give the same results in every time zone.
- The gate pins ruff's limits of complexity, arguments and statements (10, 5 and 50) instead of
  relying on ruff's defaults; finds `# isort: skip`, `# complexipy: ignore` and
  `# codespell:ignore` among the suppressions; and checks packages named `build`, `dist` or
  `recordings` like any other.
- The wait check finds more waits told to block (`wait(None)`, `get(True)`, `get(block=1)`,
  `acquire(timeout=-1)`, `wait_for(ready, None)`, `futures.wait(pending, timeout=None)`,
  `put(item, timeout=None)`, a future's `exception()`, `select()` without a timeout,
  `subprocess.getoutput`, `subprocess` under another name) and reads a timeout given by position.
- A new check refuses multiprocessing objects that hold named semaphores (queues, locks, events,
  values, arrays, pools, process pool executors), whose release by the garbage collector can
  break multiprocessing's resource tracker; data passes between processes through pipes.
- The cleanup check follows a context manager from each `yield` to its end, so it finds cleanup
  after a `with`, `if`, `for`, `match` or narrow `try` around the yield too, and takes a
  `finally` or catch-all handler for cleanup only if it does more than pass or raise.
- CI is checked to run every gate session; the push checks run from a git worktree and from a
  checkout whose path has a space; a real-device test ends a tone player that hangs.
- The tests' store guard no longer fails a finished run on Linux and macOS when pytest removes
  an earlier run that held a folder named `recordings`, and refuses a store reached through a
  link in a test's temporary folder.
- `nox -s push` runs its fresh clones (Windows and WSL) one after the other, not side by side.
- The files PyScribe 2.3.2 stores are kept in `tests/upgrades/2.3.2`, so this release is tested
  to read them.

## 2.3.2 - 2026-12-09

- When PyScribe closed on Windows while a summary was being written, closing could return before
  the summarizer's processes had ended, and they could still hold the summary's empty folder.
  Closing now returns once they are gone.
- Ending a summary on Windows could wait up to 10 s for an unrelated program that had been given
  the process id of one of the summarizer's ended processes; it waits only for the summarizer's
  own processes now.
- The transcription engine's process reports to PyScribe through a pipe instead of a queue. On
  Linux and macOS, Python's garbage collector released the queue's semaphores at moments that
  could break multiprocessing's resource tracker, which then warned that a semaphore might leak.
- Notes folders of the same name are told apart under Save as note by as much of their paths as
  it takes. Folders at the roots of drives (`C:\` and `D:\`) were both offered as `/`, `C:\Notes`
  and `D:\Notes` both as `/Notes`, and `C:\a\x\Notes` and `D:\b\x\Notes` both as `x/Notes`.

### Project

- The tests wait for events, never for time. Only `tests/hang_guards.py` reads the clock, to give
  up on a wait that should have ended long before (20 s). The gate refuses a sleep, a clock read,
  a real timeout shorter than that, NiceGUI's own clocked waits (`should_see`) and an inner pytest
  run without a time limit anywhere else in the tests, and a test fails if PyScribe's own code
  reads the real clock in it, unless the read only bounds a wait or the test records real audio
  devices. The job queue, the app's services and the remote client take their clock from outside
  for this.
- A wait that gives up names what it waited for and shows what every thread was doing.
- The tests pass fakes through PyScribe's interfaces; a check refuses monkeypatching PyScribe's
  own code, and the controller's parts cannot be swapped after it is built.
- Comments and docstrings say only what the code and the checks cannot; a check accepts each one
  under its kind (`tools/allowed_prose.toml`).
- The test harnesses clean up also when a test fails, and a check refuses a context manager whose
  cleanup a failing test would skip.
- A test run keeps its temporary folders in one folder that it removes at the end, and the smoke
  script releases its folder lock, so neither leaves folders behind.
- CI installs PulseAudio also on Ubuntu runners whose image lacks Ubuntu's own package sources.

## 2.3.1 - 2026-12-09

- The README gives the install command for a computer without an NVIDIA GPU,
  `--torch-backend cpu`. There `--torch-backend auto` picks PyTorch's build for Intel or AMD
  graphics, which PyScribe does not use, and the install failed: on Windows TorchCodec has no
  build for Intel graphics, and on Linux no current PyTorch or TorchCodec is published for
  AMD's.

## 2.3.0 - 2026-12-09

### Search

- The search finds recordings by every word they hold: the title, the date, the devices, the
  summary and the transcript, whatever their case and accents ("muller" finds "Müller"). Each
  word must be found; a word finds the words it is part of, so a word being typed finds already.
  A typo is forgiven in words of five letters and more, two from nine; numbers match whole
  numbers (but the last one, as it is typed) and are never taken for others. Accents written
  apart from their letters, as macOS stores them, are found like the others, and a word keeps its
  marks (the vowel signs of Hindi) instead of being cut at each one.
- The best hits come first: exact before misspelled, then found in the title before the date and
  the devices, the summary and the transcript; equal ones stay newest first. A recording found
  in its summary or transcript shows the line it was found in, the words found in bold.
- Transcripts are read for the search the first time it needs them and again once they change,
  off the window's thread: a few hundred long ones take a few seconds once, a search after that
  a few hundredths of a second.

### Recording

- While it records, the recording shows a lane per device with what it recorded, as a sound
  editor draws it: the loudest moments of each tenth of a second on a decibel scale, the first
  minute filling the lane and a longer recording drawn whole. A device that records nothing shows
  a flat lane at a glance; a paused recording's lanes stand still.

### Summaries

- Summaries can be written by Codex, Pi or OpenClaw instead of Claude Code (settings, Summarize
  with), with a model of the tool's own naming or its default, or by a command of your own that
  reads the instructions and the transcript on standard input and answers in Markdown (the title
  first, as a `# ` heading) or as JSON. Older settings keep Claude Code.
- Each tool runs without tools, in an empty folder, and gets the transcript on standard input
  only: Codex in its read-only sandbox with its shell, web search, plugins and every other tool
  that Codex 0.162 lists switched off; Pi with every tool, extension, skill and context file off;
  OpenClaw with every tool denied and no skills or workspace files. A model name of other
  characters than letters, digits and `. : / @ + -` is refused, as a shell could act on them.
- Your own command is split into its program and arguments as its system splits a command line:
  on Windows by the rules programs use (quotes group words, `\"` is a quote; no shell reads it
  unless it is a batch file), elsewhere as a POSIX shell would. A command with an unclosed quote
  or a control character is refused in the settings.
- A summary says what wrote it ("Summary by Pi (sonnet)"), and so does the Summarize button.
- Claude Code gets its instructions on standard input too, with the transcript, instead of on its
  command line.
- A summarizer ends with everything it started: on Windows it runs in a job object, which also
  ends its processes if PyScribe itself ends, elsewhere in a process group of its own. A process
  it leaves running (an update check) no longer holds up the summary or the empty folder it ran
  in. Its output is capped at 16 MB, and an answer that is no UTF-8 or nests deeper than Python
  can read is reported as such instead of crashing the summary.

### Notes

- Notes can go to several folders: the arrow beside **Copy Markdown** offers each folder a note
  was saved in, the latest first, and **Other folder...** saves in a new one and lists it. The
  settings list the folders (up to eight), add one, and take one off the list, which leaves its
  notes where they are. The notes folder of 2.2 is the first on the list; 2.2 still finds the
  latest one where it looks for its folder.

### Window

- Buttons with a text have a border or, for the main action, a fill; the icon buttons in the panes
  (reload, add a file, copy the summary, look for devices) have a border too. A test fails on a
  text button without either.
- The reload button above the recordings spins while the folder is read, which takes a moment
  for a big folder or one on a network drive.

### Project

- Modules hold at most 400 lines and classes at most 10 methods, and a check enforces both
  (`python -m tools limits`). The window is split into a controller package without any UI
  toolkit (`pyscribe.ui.control`) and NiceGUI views (`pyscribe.ui.view`); the recorder, the job
  queue, the remote client, the worker and the run store are split by responsibility, and so are
  the long test files. Nothing a user sees changed with it.
- The gate checks more: cognitive complexity of at most 15 (complexipy), no import cycles at any
  level of the package, each contained library (PyTorch, the Whisper, pyannote, onnx-asr and
  Hugging Face libraries, the audio and web server libraries) imported by its one owning module,
  a domain layer that does no I/O, dead code in the code beside the tests on its own, every wait
  given a timeout, imports of the tests and tools declared in a dependency group, no TODO
  comments, strict pytest options (`strict = true`), and credentials in what a commit stages and
  in every commit (gitleaks).
- `nox -s mutants` runs mutation tests (mutmut) of the functions it is given, in WSL on Windows;
  the tests of this release's changes were checked with it.
- The tests fail when one opens a file outside its temporary folders and the repository, such as
  a real recording or settings file elsewhere; property tests draw the same examples in every
  gate run, and `nox -s properties` draws fresh ones before a release.
- What PyScribe 2.2.0 stores is kept in `tests/upgrades` and read by the tests, so a release
  reads what the one before it wrote.
- CI runs every session of the gate, and the tests at the lowest versions, on Windows, macOS and
  Linux, with the exact uv that builds the package (`uv_build` is pinned to it). A weekly job
  looks up known advisories of the locked, the lowest and the newest versions (`nox -s audit`,
  with `uv audit`); the floors of PyTorch (2.13), OpenTelemetry (1.45.2) and pytest (9.0.3) rose
  past versions with advisories.
- A status request to the remote worker that gets no answer within two minutes counts as an
  outage, as an unreachable worker does, instead of waiting for good.
- `AGENTS.md` records the gate and the decisions the rules leave open.

## 2.2.0 - 2026-12-07

### Recordings list

- Each transcribed recording shows its words and speakers in the list. The counts are kept with
  the transcription status, so listing still reads no transcript; recordings transcribed before
  2.2 are counted once, when PyScribe starts.
- Recordings can be archived: **Archive** takes one out of the list, **Show N archived
  recordings** at the end of the list shows them again, and **Unarchive** brings one back. The
  list no longer stops at twelve with "Show N older": it shows every recording not archived.
- Several recordings can be selected: Ctrl-click (Cmd-click on a Mac) adds or removes one,
  Shift-click selects a range. The middle pane then offers Transcribe, Summarize, Save notes,
  Archive, Unarchive, Delete audio and Delete for all of them. Each button says how many it
  suits and leaves the others alone (a recording without audio is not transcribed, one with a
  transcript is not transcribed again), and what was skipped is said with the reason. Summaries
  are written one after another and stop at the first that fails.

### Notes

- A recording's Markdown note can be saved as a file: the arrow next to **Copy Markdown** saves
  it as `YYYYMMDD - title.md` in a notes folder chosen the first time (an Obsidian vault, say;
  the settings show and change it). Saved again, the recording's note is replaced only after
  asking, since it may hold what was added to it; a file of that name that is another
  recording's note or one of your own is left alone, and the note is saved as
  `YYYYMMDD - title (2).md`. A notes folder that is gone is not made again. Obsidian cannot paste
  a file into one of its folders, so the note is saved there directly.
- The front matter of a note names its recording (`recording: "2026-11-26_09-30-00"`).

### Fixes

- A recording still being recorded is refused by the app itself, not only by the window, when
  asked to be transcribed; deleting audio that is deleted already says so, and so does deleting
  a recording that another window deleted (it spoke of a player holding its files).

### Project

- `notes.json` gains `archived` and `transcription.json` gains `counts`; both only add fields,
  so PyScribe 2.1 reads what 2.2 writes. A test reads every saved format with a field from a
  later version in each of its objects, and fails for a stored model it does not try.
- httpx2 2.17.0 and uvicorn 0.55.0 in the lock file.
- The UI tests share their setup in `tests/ui_harness.py`; the list and the actions on several
  have test files of their own.
- The smoke script also checks the counts, saves a note as a file, archives, and acts on two
  recordings at once (`several`).
- A repository check finds invisible direction marks and overrides in text files, which can make
  code read other than it runs; such characters are written as escapes.

## 2.1.4 - 2026-12-07

### Recording

- A headset that a call app resets (Teams switching it to calls) and a microphone that comes back
  (through a KVM switch, or plugged in again) are found again without pressing Refresh. On
  Windows and macOS the audio system sees such a device only after a restart, and only Refresh
  restarted it, with every meter closed first: until then the meters logged "Cannot meter ...
  Unanticipated host error", and a recording lost the device until it was stopped. Now a device
  that fails to open restarts the audio system, and the other devices' streams are opened again
  in place: they pause for about a tenth of a second, and their tracks keep their timing. While a
  device stays away, the restart is tried less and less often, at least every 30 seconds. A
  device that comes back at another rate is never opened at its old one; a recording reports it.
- A selected device that is not plugged in is looked for on its own while nothing records (after
  4 seconds, then less and less often, at least every 30 seconds), so when it comes back it shows
  up and the "Selected but not connected" hint goes away without Refresh. The hint can be closed;
  it shows again when another device goes missing.

### Summaries

- Claude writes the summary in the language the meeting was transcribed in, title and headings
  included. It used to be asked only for "the language of the transcript", in English, with
  English section names, and could answer a German meeting in English.

### Project

- huggingface-hub 2.6.0 in the lock file.
- Issues can be filed as feature requests (labelled enhancement), not only as bug reports.
- The check that every wait in the tests ends before the test timeout also finds waits without
  any timeout; the fake sound server's two such waits now give up after 20 s.

## 2.1.3 - 2026-12-06

### Recording

- The save folder can no longer change under work on the recordings. While a recording opens its
  devices (seconds, if the system asks for microphone access) or is stopped and queued, a
  transcription writes its first status, a summary is written, a file is imported, a title is
  saved or a recording or its audio is deleted, changing the folder is refused. While the folder
  changes (also from another window), such work and a second change are refused with "The save
  folder is being changed; try again in a moment." A recording started at that moment used to
  stay in the old folder, and stopping it failed.

### Project

- A test waits at most 20 s for one thing (`fakes.WAIT_S`), less than the 30 s a test may run.
  On Windows a test that runs out of time ends its whole test process, and CI showed only
  "worker crashed"; now a hang fails with the test's own message. A check finds longer waits.
- `hardware/bench.py --clips` refuses a count below 1 instead of failing on an empty list.

## 2.1.2 - 2026-12-06

### Project

- Every test that waits for a thread or process with a timeout checks that it ended. A wait that
  timed out used to pass silently, and the test went on as if the work were done. A check in
  `tests/test_repo_hygiene.py` finds any new one.

## 2.1.1 - 2026-12-06

### Remote worker

- A remote job asks the worker for its status at once, also on a computer that has just
  started; it used to wait for the first second after start-up to pass.

### Project

- The gate (`uv run nox`) runs in about two minutes instead of twenty:
  - The tests run in several processes (pytest-xdist).
  - Each test file runs alone, several at a time.
  - mypy checks Windows, macOS and Linux at once, each with its own cache.
  - Two measured causes of the slow test run are gone. The stub check left mypy's model of the
    libraries (about two million objects) in the test process, which slowed every later garbage
    collection. Tests that need downloads or audio devices were imported on every run; they are
    now collected only by `nox -s models` and `nox -s audio`.
- `uv run nox -s push`, which the pre-push hook runs, runs the gate and the lowest dependency
  versions from fresh clones of HEAD on Windows and in WSL side by side. The lowest versions left
  the commit gate.
- The interface tests run without engine processes and without the longer waits they were given;
  the timings that tests used to patch are parameters (remote worker, Claude command, engine
  process, PulseAudio, recorder).
- The development tools need pytest 8.4 and pytest-asyncio 1.4: older pytest-asyncio leaves an
  event loop open when the tests run in some orders, which then fails a later test.
- Hypothesis needs 6.151.5. Older ones fail property tests at random when the tests run in
  several processes: a first example takes over a second to draw, or (in CI) a warning that
  their random generator could be garbage collected.
- Three remote-worker tests wait for the upload or status request that Abort leaves running to
  end, instead of letting it run on into later tests. One of them looked at the track file before
  the upload had opened it, which on Linux and macOS left the abort check uncovered in most runs.
- The stress test of Abort racing the job queue keeps its statuses in memory. Flushing a few
  hundred of them to the disk took longer than the 30 s a test may run on a Windows CI runner,
  which then ended the test process.
- The tests that run pytest themselves give it a configuration of its own. Without one it took
  the settings of a checkout around its temporary folder (`nox -s push` puts that folder in one)
  and, on Windows, failed when another test's temporary folder vanished meanwhile.

## 2.1.0 - 2026-12-05

### Recording

- A level meter whose device stopped no longer keeps it open, so Refresh finds newly plugged
  devices again, and the window no longer waits while a meter's device is reopened.
- The window stays responsive while Record, Stop or a device change opens and closes devices;
  pressing a button again meanwhile does nothing. Long stretches of silence on a speaker no
  longer freeze it either.
- A selected device that cannot be opened no longer stops the recording: the others record, and
  it joins once it opens. Removing a device during a recording asks first.
- A recording pauses while the computer sleeps instead of recording the sleep as silence;
  **Resume** continues it. A speaker that has played nothing for a minute is pointed out, since a
  call may use another output of the same headset.
- On macOS, a speaker whose sample rate changes (AirPods during a call, say) keeps recording;
  its sound is converted instead of lost.
- Two devices with the same name are listed separately, as "(2)", "(3)".
- An added video is stored as its sound alone (FLAC), with the sound's length.
- Closing the window during a recording saves it and queues its transcription.

### Transcription

- The first start chooses the device the computer can use: the processor on a Mac or without an
  NVIDIA driver, the GPU otherwise. A PyTorch without CUDA support is named as such, with the fix.
- Engine errors read as sentences that say what to do, without Python class names.
- One PyScribe runs per save folder, also with another settings file, so a second one cannot mark
  the first one's work as interrupted.
- A crash-recovered recording with one damaged track is transcribed from the others. An aborted
  model conversion leaves no half-converted copy behind.
- Recordings are listed by when they began, also across a change of daylight saving time.

### Remote worker

- A job left on the worker by a network outage, or by an Abort the worker did not answer, is
  released during the session, also when the recording is transcribed again.
- Abort stops an upload at once and no longer waits for a slow worker.
- The worker refuses tokens shorter than 16 characters and says how to make one; `--port` is
  checked, and a port in use is named at start.
- The worker reports its version and whether it has a Hugging Face token. Without one, a job with
  speaker separation is refused before the upload; when app and worker versions differ, errors say
  which side to update. A restarted worker is named as the cause of a lost job.

### Interface

- Windows narrower than a laptop screen, down to a phone's width, reach the devices and the
  recordings through buttons in the header; the recording state stays visible.
- Every open window shows renames, summaries, deletes and imports from the others within a second.
  Deleting the shown recording selects the next one. A redraw keeps the selected text and the
  keyboard focus.
- Progress shows percentages, in the list as well. The summary button reads **Summarize again**
  once there is a summary; a title is limited while typing.
- Hugging Face: a mistyped token is called rejected (not "terms not accepted"), and a stored token
  can be replaced in the settings.
- The save folder can no longer change while a summary or an import runs.
- The folder path shows correctly on macOS and Linux. **Copy** says when the clipboard refused.
- Other websites cannot embed PyScribe's page. The browser and server modes print their address.
- Messages are also kept in `pyscribe.log` in the platform's log folder (1 MB, three older files).
- Clearer wording, colours and dialogs throughout.

### Project

- The gate's own checks are harder to loosen; the hand-written library stubs are checked
  against the libraries; the domain layer may import only the standard library and pydantic.
- The model adapters run weekly against the real ML libraries with tiny models
  (`nox -s models`); the smoke script drives the app's own flows.
- CI runs each test file alone and the lowest dependency versions on Windows, macOS and Linux.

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
