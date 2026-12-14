# Anki Audio Loudness Normalizer

<!-- Screenshot here -->

Normalizes Anki card audio in `collection.media` to a consistent perceived loudness (EBU R128 / LUFS) using two-pass `ffmpeg loudnorm`, with optional de-essing and leading/trailing silence trimming.

## Requirements

- `ffmpeg` and `ffprobe` installed (e.g. `brew install ffmpeg`).

## Features

- Two-pass EBU R128 loudness normalization (default `-16.0 LUFS`, `-1.5 dBTP`).
- Optional de-esser and leading/trailing silence trimmer (preserves internal pauses).
- Batch normalize by deck, collection, or selected notes in the Browser (**Tools → Audio Loudness Normalizer...** / **Notes → Normalize Selected Notes' Audio...**).
- Optional auto-normalization for newly added notes, including AnkiConnect (**Tools → Auto-Normalize New Audio**).
- Optional automatic backups with one-click restore, and note tagging (`audio_normalized`).

## Installation

1. Open Anki and go to **Tools → Add-ons → Open Add-ons Folder...**
2. Clone this repository into `addons21`:
   ```bash
   git clone https://github.com/aramrw/anki_audio_normalizer.git audio_normalizer
   ```
3. Restart Anki.
