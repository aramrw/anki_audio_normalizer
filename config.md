# Audio Loudness Normalizer

Normalizes card audio files in `collection.media` to a consistent perceived loudness (EBU R128 / LUFS) using two-pass `ffmpeg loudnorm`.

## Options

- **`target_lufs`** (default `-16.0`): Target integrated loudness in LUFS. `-16.0` is the podcast/spoken-audio standard; `-14.0` is louder (YouTube/Spotify); `-18.0` is slightly quieter with extra headroom.
- **`true_peak_dbtp`** (default `-1.5`): Maximum true peak ceiling in dBTP to prevent clipping.
- **`lra`** (default `11.0`): Target loudness range in LU.
- **`skip_tolerance_lu`** (default `0.5`): Skip re-encoding files already within this many LU of `target_lufs` (and below `true_peak_dbtp`) when de-essing is off.
- **`deess_enabled`** (default `true`): Apply `ffmpeg`'s `deesser` filter before loudness normalization to soften harsh `"s"`/`"sh"` sibilance.
- **`deess_intensity`** (default `0.4`): De-esser strength from `0.0` (off) to `1.0` (strong). `0.3`–`0.5` is natural for speech; higher values can sound lispy.
- **`deess_max`** (default `0.5`): Maximum de-essing reduction (`0.0` to `1.0`).
- **`deess_freq`** (default `0.5`): Sibilance center frequency parameter (`0.0` to `1.0`).
- **`trim_silence_enabled`** (default `true`): Trim leading and trailing silence/room noise (e.g. untrimmed Forvo clips). Runs after loudness normalization so threshold detection is consistent across quiet and loud recordings, and uses `areverse` so internal pauses inside sentences are never cut.
- **`trim_silence_threshold_db`** (default `-38.0`): RMS threshold in dB below which leading/trailing audio is treated as silence (`-60` to `-15`). Lower values are gentler/safer; higher values trim louder background hiss.
- **`trim_silence_pad_start_sec`** (default `0.05`): Keep this many seconds (50 ms) of padding before speech starts to avoid clipping leading consonants.
- **`trim_silence_pad_end_sec`** (default `0.08`): Keep this many seconds (80 ms) of padding after speech ends to avoid cutting off trailing breaths/consonants.
- **`trim_silence_min_duration_sec`** (default `0.02`): Minimum duration of audio above threshold required to trigger speech start/end detection.
- **`auto_normalize_on_add`** (default `true`): Automatically normalize audio files referenced on newly added notes (works for both Add Cards and AnkiConnect).
- **`tag_notes`** (default `true`): Add `tag_name` to processed notes that have audio.
- **`tag_name`** (default `"audio_normalized"`): Anki tag added to normalized notes so unnormalized notes can be found via `-tag:audio_normalized`.
- **`keep_backups`** (default `true`): Save original audio files in `user_files/backups/` before modifying them.
- **`max_workers`** (default `6`): Number of parallel `ffmpeg` workers for batch runs.
- **`ffmpeg_path`** / **`ffprobe_path`**: Optional explicit paths if `ffmpeg`/`ffprobe` are not in standard locations.
