# Security

## Report a vulnerability

Use GitHub's private reporting: the repository's **Security** tab, **Report a vulnerability**. Do
not open a public issue. Say what you did, what happened and which version
(`pyscribe --version`). Only the latest 2.x release gets fixes.

Never attach recordings, transcripts, settings files or tokens to a report; describe them.

## What to know when you run it

- **The UI server listens on localhost only** (`pyscribe --mode server`) and answers only requests
  addressed to this computer. Do not put it behind a public reverse proxy.
- **The worker API (`pyscribe-worker`) is plain HTTP with a bearer token.** Anyone who sees the
  traffic can read the audio and the token. Run it on a trusted network, or behind a TLS proxy or a
  VPN, with a long random `PYSCRIBE_WORKER_TOKEN`.
- **Tokens are stored in plain text:** the worker token in the settings file, the Hugging Face
  token where Hugging Face's tools keep it. Protect those files like any credential.
- **Transcripts reach the summarizer you chose** (Anthropic through Claude Code by default) only
  when you press **Summarize** or turn on *Summarize automatically after transcribing*; see the
  README's Privacy section.
