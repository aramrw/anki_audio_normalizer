from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

AUDIO_EXTENSIONS = {
    ".mp3",
    ".m4a",
    ".aac",
    ".ogg",
    ".opus",
    ".wav",
    ".flac",
    ".webm",
}

SOUND_TAG_RE = re.compile(r"\[sound:([^\]]+)\]")
LOUDNORM_JSON_RE = re.compile(r'\{[^{}]*"input_i"[^{}]*\}', re.DOTALL)

COMMON_BIN_DIRS = (
    "/opt/homebrew/bin",
    "/usr/local/bin",
    "/usr/bin",
)

OPUS_SAMPLE_RATES = (8000, 12000, 16000, 24000, 48000)


@dataclass(frozen=True)
class NormalizeSettings:
    target_lufs: float = -16.0
    true_peak_dbtp: float = -1.5
    lra: float = 11.0
    skip_tolerance_lu: float = 0.5
    deess_enabled: bool = True
    deess_intensity: float = 0.4
    deess_max: float = 0.5
    deess_freq: float = 0.5
    trim_silence_enabled: bool = True
    trim_silence_threshold_db: float = -38.0
    trim_silence_pad_start_sec: float = 0.05
    trim_silence_pad_end_sec: float = 0.08
    trim_silence_min_duration_sec: float = 0.02
    keep_backups: bool = True
    ffmpeg_path: str = ""
    ffprobe_path: str = ""

    def deess_active(self) -> bool:
        return bool(self.deess_enabled and self.deess_intensity > 0.0)

    def deess_filter(self) -> Optional[str]:
        if not self.deess_active():
            return None
        intensity = max(0.0, min(1.0, float(self.deess_intensity)))
        max_deess = max(0.0, min(1.0, float(self.deess_max)))
        freq = max(0.0, min(1.0, float(self.deess_freq)))
        return f"deesser=i={intensity:.3f}:m={max_deess:.3f}:f={freq:.3f}"

    def cache_signature(self) -> str:
        if not self.deess_active():
            return "off"
        return f"{self.deess_intensity:.3f}:{self.deess_max:.3f}:{self.deess_freq:.3f}"

    def trim_active(self) -> bool:
        return bool(self.trim_silence_enabled)

    def _clamped_trim_params(self) -> tuple[float, float, float, float]:
        thresh = max(-80.0, min(-5.0, float(self.trim_silence_threshold_db)))
        pad_start = max(0.0, min(1.0, float(self.trim_silence_pad_start_sec)))
        pad_end = max(0.0, min(1.0, float(self.trim_silence_pad_end_sec)))
        min_dur = max(0.0, min(0.5, float(self.trim_silence_min_duration_sec)))
        return (thresh, pad_start, pad_end, min_dur)

    def trim_filter(self) -> Optional[str]:
        if not self.trim_active():
            return None
        thresh, pad_start, pad_end, min_dur = self._clamped_trim_params()
        # Trim leading silence, reverse, trim trailing silence, reverse back so internal pauses stay intact.
        return (
            f"silenceremove=start_periods=1:start_duration={min_dur:.3f}:"
            f"start_threshold={thresh:.1f}dB:start_silence={pad_start:.3f}:detection=rms,"
            f"areverse,"
            f"silenceremove=start_periods=1:start_duration={min_dur:.3f}:"
            f"start_threshold={thresh:.1f}dB:start_silence={pad_end:.3f}:detection=rms,"
            f"areverse"
        )

    def trim_signature(self) -> str:
        if not self.trim_active():
            return "off"
        thresh, pad_start, pad_end, min_dur = self._clamped_trim_params()
        return f"{thresh:.1f}:{pad_start:.3f}:{pad_end:.3f}:{min_dur:.3f}"


@dataclass(frozen=True)
class FileResult:
    filename: str
    status: str  # "normalized", "already_ok", "cached", "skipped_silent", "missing", "error"
    input_lufs: Optional[float] = None
    output_lufs: Optional[float] = None
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.status in ("normalized", "already_ok", "cached", "skipped_silent")


def resolve_binary(name: str, configured_path: str = "") -> Optional[str]:
    """Resolve an executable path, checking macOS Homebrew paths when GUI PATH is minimal."""
    if configured_path:
        expanded = os.path.expanduser(configured_path.strip())
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded

    found = shutil.which(name)
    if found:
        return found

    for directory in COMMON_BIN_DIRS:
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def is_supported_audio_filename(filename: str) -> bool:
    if not filename or "/" in filename or "\\" in filename:
        # Anki media files live flat in collection.media; reject path traversal.
        base = os.path.basename(filename)
        if base != filename:
            return False
    return Path(filename).suffix.lower() in AUDIO_EXTENSIONS


def extract_audio_filenames(fields: Sequence[str]) -> list[str]:
    """Return deduplicated supported audio filenames referenced via [sound:...] tags."""
    seen: set[str] = set()
    result: list[str] = []
    for field_text in fields:
        if not field_text or "[sound:" not in field_text:
            continue
        for match in SOUND_TAG_RE.finditer(field_text):
            fname = match.group(1).strip()
            if not fname or fname in seen:
                continue
            if is_supported_audio_filename(fname):
                seen.add(fname)
                result.append(fname)
    return result


class _FileLockPool:
    """Per-filename mutex pool so concurrent callers never modify the same file at once."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    def lock_for(self, key: str) -> threading.Lock:
        with self._guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._locks[key] = lock
            return lock


_FILE_LOCKS = _FileLockPool()


class NormalizedIndex:
    """Tracks already-normalized files by (target_lufs, size, mtime_ns) to avoid re-encoding."""

    def __init__(self, index_path: Path) -> None:
        self.path = index_path
        self._lock = threading.Lock()
        self._entries: dict[str, dict] = {}
        self._dirty = False
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._entries = data
        except Exception:
            self._entries = {}

    def is_current(
        self,
        filename: str,
        file_path: Path,
        target_lufs: float,
        deess_sig: str = "off",
        trim_sig: str = "off",
    ) -> bool:
        try:
            st = file_path.stat()
        except OSError:
            return False
        with self._lock:
            entry = self._entries.get(filename)
            if not isinstance(entry, dict):
                return False
            return (
                abs(float(entry.get("target_lufs", 9999.0)) - target_lufs) < 1e-6
                and str(entry.get("deess", "off")) == deess_sig
                and str(entry.get("trim", "off")) == trim_sig
                and int(entry.get("size", -1)) == st.st_size
                and int(entry.get("mtime_ns", -1)) == st.st_mtime_ns
            )

    def record(
        self,
        filename: str,
        file_path: Path,
        target_lufs: float,
        status: str,
        deess_sig: str = "off",
        trim_sig: str = "off",
    ) -> None:
        try:
            st = file_path.stat()
        except OSError:
            return
        with self._lock:
            self._entries[filename] = {
                "target_lufs": round(float(target_lufs), 3),
                "deess": deess_sig,
                "trim": trim_sig,
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "status": status,
            }
            self._dirty = True

    def remove_many(self, filenames: Iterable[str]) -> None:
        with self._lock:
            for fname in filenames:
                if fname in self._entries:
                    del self._entries[fname]
                    self._dirty = True

    def save(self) -> None:
        with self._lock:
            if not self._dirty:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(self._entries, ensure_ascii=False, indent=2)
            tmp_path = self.path.with_suffix(".tmp")
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, self.path)
            self._dirty = False


class BackupManager:
    """Stores original copies of modified audio files outside collection.media."""

    def __init__(self, backup_dir: Path) -> None:
        self.backup_dir = backup_dir

    def ensure_backup(self, filename: str, source_path: Path) -> None:
        """Copy original file once; never overwrite an existing original backup."""
        dest = self.backup_dir / filename
        if dest.exists():
            return
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        tmp_dest = self.backup_dir / f".tmp_{os.getpid()}_{threading.get_ident()}_{filename}"
        try:
            shutil.copy2(source_path, tmp_dest)
            if not dest.exists():
                os.replace(tmp_dest, dest)
        finally:
            if tmp_dest.exists():
                try:
                    tmp_dest.unlink()
                except OSError:
                    pass

    def stats(self) -> tuple[int, int]:
        if not self.backup_dir.is_dir():
            return (0, 0)
        count = 0
        total_bytes = 0
        for p in self.backup_dir.iterdir():
            if p.is_file() and not p.name.startswith(".tmp_"):
                count += 1
                try:
                    total_bytes += p.stat().st_size
                except OSError:
                    pass
        return (count, total_bytes)

    def restore_all(self, media_dir: Path, index: Optional[NormalizedIndex] = None) -> int:
        if not self.backup_dir.is_dir():
            return 0
        restored: list[str] = []
        for p in self.backup_dir.iterdir():
            if not p.is_file() or p.name.startswith(".tmp_"):
                continue
            target = media_dir / p.name
            shutil.copy2(p, target)
            p.unlink()
            restored.append(p.name)
        if index is not None and restored:
            index.remove_many(restored)
            index.save()
        return len(restored)


_ENCODER_CACHE_LOCK = threading.Lock()
_ENCODER_CACHE: dict[str, set[str]] = {}


def _available_encoders(ffmpeg_bin: str) -> set[str]:
    with _ENCODER_CACHE_LOCK:
        cached = _ENCODER_CACHE.get(ffmpeg_bin)
        if cached is not None:
            return cached

    encoders: set[str] = set()
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                parts = line.strip().split()
                if len(parts) >= 2 and parts[0].startswith("A"):
                    encoders.add(parts[1])
    except Exception:
        pass

    with _ENCODER_CACHE_LOCK:
        _ENCODER_CACHE[ffmpeg_bin] = encoders
    return encoders


def _codec_args_for_extension(
    ext: str,
    sample_rate: Optional[int],
    ffmpeg_bin: str,
) -> list[str]:
    ext = ext.lower()
    encoders = _available_encoders(ffmpeg_bin)
    use_opus_in_ogg = ext == ".ogg" and "libvorbis" not in encoders

    sr_args: list[str] = []
    if sample_rate and sample_rate > 0:
        if ext in (".opus", ".webm") or use_opus_in_ogg:
            target_sr = sample_rate if sample_rate in OPUS_SAMPLE_RATES else 48000
            sr_args = ["-ar", str(target_sr)]
        else:
            sr_args = ["-ar", str(sample_rate)]

    if ext == ".mp3":
        return [*sr_args, "-c:a", "libmp3lame", "-q:a", "2", "-f", "mp3"]
    if ext == ".m4a":
        return [*sr_args, "-c:a", "aac", "-b:a", "128k", "-f", "mp4"]
    if ext == ".aac":
        return [*sr_args, "-c:a", "aac", "-b:a", "128k", "-f", "adts"]
    if ext == ".ogg":
        if not use_opus_in_ogg:
            return [*sr_args, "-c:a", "libvorbis", "-q:a", "5", "-f", "ogg"]
        return [*sr_args, "-c:a", "libopus", "-b:a", "96k", "-f", "ogg"]
    if ext == ".opus":
        return [*sr_args, "-c:a", "libopus", "-b:a", "96k", "-f", "opus"]
    if ext == ".wav":
        return [*sr_args, "-c:a", "pcm_s16le", "-f", "wav"]
    if ext == ".flac":
        return [*sr_args, "-c:a", "flac", "-f", "flac"]
    if ext == ".webm":
        return [*sr_args, "-c:a", "libopus", "-b:a", "96k", "-f", "webm"]
    return sr_args


def _probe_sample_rate(ffprobe_bin: Optional[str], file_path: Path) -> Optional[int]:
    if not ffprobe_bin:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=sample_rate",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode != 0:
            return None
        val = int(proc.stdout.strip().splitlines()[0])
        return val if val > 0 else None
    except Exception:
        return None


def _probe_duration(ffprobe_bin: Optional[str], file_path: Path) -> Optional[float]:
    if not ffprobe_bin:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode != 0:
            return None
        lines = proc.stdout.strip().splitlines()
        if not lines:
            return None
        val = float(lines[0])
        return val if math.isfinite(val) and val > 0.0 else None
    except Exception:
        return None


def _parse_loudnorm_stats(stderr_text: str) -> Optional[dict]:
    matches = list(LOUDNORM_JSON_RE.finditer(stderr_text))
    if not matches:
        return None
    try:
        return json.loads(matches[-1].group(0))
    except Exception:
        return None


def _parse_finite_float(value: object) -> Optional[float]:
    try:
        num = float(str(value))
        return num if math.isfinite(num) else None
    except Exception:
        return None


def normalize_audio_file(
    filename: str,
    media_dir: Path,
    settings: NormalizeSettings,
    index: Optional[NormalizedIndex] = None,
    backups: Optional[BackupManager] = None,
    force: bool = False,
) -> FileResult:
    """Measure and normalize a single audio file in collection.media using two-pass loudnorm."""
    file_path = media_dir / filename
    if not file_path.is_file():
        return FileResult(filename=filename, status="missing", error="File not found")

    ffmpeg_bin = resolve_binary("ffmpeg", settings.ffmpeg_path)
    if not ffmpeg_bin:
        return FileResult(filename=filename, status="error", error="ffmpeg executable not found")
    ffprobe_bin = resolve_binary("ffprobe", settings.ffprobe_path)

    deess_sig = settings.cache_signature()
    deess_prefix = settings.deess_filter()
    trim_sig = settings.trim_signature()
    trim_suffix = settings.trim_filter()

    lock = _FILE_LOCKS.lock_for(str(file_path))
    with lock:
        if not file_path.is_file():
            return FileResult(filename=filename, status="missing", error="File not found")

        if (
            not force
            and index is not None
            and index.is_current(filename, file_path, settings.target_lufs, deess_sig, trim_sig)
        ):
            return FileResult(filename=filename, status="cached")

        # Pass 1: measure integrated loudness and true peak (after de-esser if enabled).
        loudnorm_pass1 = (
            f"loudnorm=I={settings.target_lufs}:TP={settings.true_peak_dbtp}:"
            f"LRA={settings.lra}:print_format=json"
        )
        pass1_filter = f"{deess_prefix},{loudnorm_pass1}" if deess_prefix else loudnorm_pass1
        try:
            p1 = subprocess.run(
                [
                    ffmpeg_bin,
                    "-hide_banner",
                    "-nostats",
                    "-i",
                    str(file_path),
                    "-vn",
                    "-sn",
                    "-dn",
                    "-af",
                    pass1_filter,
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
        except Exception as exc:
            return FileResult(filename=filename, status="error", error=str(exc))

        if p1.returncode != 0:
            err_tail = (p1.stderr or "").strip().splitlines()
            msg = err_tail[-1] if err_tail else f"ffmpeg pass 1 exited with {p1.returncode}"
            return FileResult(filename=filename, status="error", error=msg)

        stats = _parse_loudnorm_stats(p1.stderr or "")
        if not stats:
            return FileResult(filename=filename, status="error", error="Failed to parse loudnorm stats")

        input_i = _parse_finite_float(stats.get("input_i"))
        input_tp = _parse_finite_float(stats.get("input_tp"))
        input_lra = _parse_finite_float(stats.get("input_lra"))
        input_thresh = _parse_finite_float(stats.get("input_thresh"))
        target_offset = _parse_finite_float(stats.get("target_offset"))

        if input_i is None or input_tp is None or input_lra is None or input_thresh is None or target_offset is None:
            # Silent or near-empty audio clip; leave untouched.
            return FileResult(filename=filename, status="skipped_silent")

        if (
            not settings.deess_active()
            and not settings.trim_active()
            and abs(input_i - settings.target_lufs) <= settings.skip_tolerance_lu
            and input_tp <= settings.true_peak_dbtp
        ):
            if index is not None:
                index.record(filename, file_path, settings.target_lufs, "already_ok", deess_sig, trim_sig)
            return FileResult(
                filename=filename,
                status="already_ok",
                input_lufs=input_i,
                output_lufs=input_i,
            )

        if settings.keep_backups and backups is not None:
            try:
                backups.ensure_backup(filename, file_path)
            except Exception as exc:
                return FileResult(filename=filename, status="error", error=f"Backup failed: {exc}")

        sample_rate = _probe_sample_rate(ffprobe_bin, file_path)
        ext = file_path.suffix.lower()
        codec_args = _codec_args_for_extension(ext, sample_rate, ffmpeg_bin)

        loudnorm_pass2 = (
            f"loudnorm=I={settings.target_lufs}:TP={settings.true_peak_dbtp}:"
            f"LRA={settings.lra}:measured_I={input_i}:measured_TP={input_tp}:"
            f"measured_LRA={input_lra}:measured_thresh={input_thresh}:"
            f"offset={target_offset}:linear=true:print_format=json"
        )
        base_pass2_filter = f"{deess_prefix},{loudnorm_pass2}" if deess_prefix else loudnorm_pass2
        pass2_filter = f"{base_pass2_filter},{trim_suffix}" if trim_suffix else base_pass2_filter

        fd, tmp_name = tempfile.mkstemp(prefix="anki_norm_", suffix=ext)
        os.close(fd)
        tmp_path = Path(tmp_name)

        def _run_pass2(filter_str: str) -> tuple[Optional[subprocess.CompletedProcess], Optional[str]]:
            cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-nostats",
                "-y",
                "-i",
                str(file_path),
                "-vn",
                "-sn",
                "-dn",
                "-af",
                filter_str,
                *codec_args,
                str(tmp_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if proc.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
                err_tail = (proc.stderr or "").strip().splitlines()
                msg = err_tail[-1] if err_tail else f"ffmpeg pass 2 exited with {proc.returncode}"
                return (None, msg)
            return (proc, None)

        try:
            p2, err_msg = _run_pass2(pass2_filter)
            if p2 is None:
                return FileResult(filename=filename, status="error", error=err_msg or "ffmpeg pass 2 failed")

            if trim_suffix and ffprobe_bin:
                out_dur = _probe_duration(ffprobe_bin, tmp_path)
                if out_dur is None or out_dur < 0.05:
                    # Trimming removed the whole clip; fall back to normalized-only output.
                    p2, err_msg = _run_pass2(base_pass2_filter)
                    if p2 is None:
                        return FileResult(filename=filename, status="error", error=err_msg or "ffmpeg pass 2 failed")

            out_stats = _parse_loudnorm_stats(p2.stderr or "")
            output_i = _parse_finite_float(out_stats.get("output_i")) if out_stats else None

            # Replace original file atomically (or via shutil.move across filesystems).
            try:
                os.replace(tmp_path, file_path)
            except OSError:
                shutil.move(str(tmp_path), str(file_path))

            if index is not None:
                index.record(filename, file_path, settings.target_lufs, "normalized", deess_sig, trim_sig)

            return FileResult(
                filename=filename,
                status="normalized",
                input_lufs=input_i,
                output_lufs=output_i,
            )
        except Exception as exc:
            return FileResult(filename=filename, status="error", error=str(exc))
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
