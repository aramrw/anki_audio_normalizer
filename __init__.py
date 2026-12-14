from __future__ import annotations

import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from anki import hooks as anki_hooks
from aqt import gui_hooks, mw
from aqt.operations import QueryOp
from aqt.qt import (
    QAction,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    Qt,
    QVBoxLayout,
)
from aqt.utils import openFolder, showInfo, showWarning, tooltip

from .normalizer import (
    BackupManager,
    FileResult,
    NormalizedIndex,
    NormalizeSettings,
    extract_audio_filenames,
    normalize_audio_file,
    resolve_binary,
)

ADDON_DIR = Path(__file__).resolve().parent
USER_FILES_DIR = ADDON_DIR / "user_files"

DEFAULT_CONFIG: dict[str, Any] = {
    "target_lufs": -16.0,
    "true_peak_dbtp": -1.5,
    "lra": 11.0,
    "skip_tolerance_lu": 0.5,
    "deess_enabled": True,
    "deess_intensity": 0.4,
    "deess_max": 0.5,
    "deess_freq": 0.5,
    "trim_silence_enabled": True,
    "trim_silence_threshold_db": -38.0,
    "trim_silence_pad_start_sec": 0.05,
    "trim_silence_pad_end_sec": 0.08,
    "trim_silence_min_duration_sec": 0.02,
    "auto_normalize_on_add": True,
    "tag_notes": True,
    "tag_name": "audio_normalized",
    "keep_backups": True,
    "max_workers": 6,
    "ffmpeg_path": "",
    "ffprobe_path": "",
}

_auto_action: Optional[QAction] = None
_index_cache: dict[str, NormalizedIndex] = {}
_index_cache_lock = threading.Lock()


def _get_config() -> dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    if mw is not None and mw.addonManager is not None:
        loaded = mw.addonManager.getConfig(__name__)
        if isinstance(loaded, dict):
            cfg.update(loaded)
    return cfg


def _save_config(cfg: dict[str, Any]) -> None:
    if mw is not None and mw.addonManager is not None:
        mw.addonManager.writeConfig(__name__, cfg)
    _sync_menu_state(cfg)


def _sync_menu_state(cfg: Optional[dict[str, Any]] = None) -> None:
    if _auto_action is None:
        return
    if cfg is None:
        cfg = _get_config()
    _auto_action.setChecked(bool(cfg.get("auto_normalize_on_add", True)))


def _sanitize_profile_dir_name(media_dir: Path) -> str:
    raw = media_dir.parent.name or "default"
    return re.sub(r'[<>:"/\\|?*]', "_", raw)


def _profile_storage(media_dir: Path) -> tuple[NormalizedIndex, BackupManager]:
    profile_key = _sanitize_profile_dir_name(media_dir)
    profile_dir = USER_FILES_DIR / "profiles" / profile_key
    index_path = profile_dir / "normalized_index.json"
    backup_dir = profile_dir / "backups"

    with _index_cache_lock:
        index = _index_cache.get(str(index_path))
        if index is None:
            index = NormalizedIndex(index_path)
            _index_cache[str(index_path)] = index

    return index, BackupManager(backup_dir)


def _settings_from_config(cfg: dict[str, Any]) -> NormalizeSettings:
    return NormalizeSettings(
        target_lufs=float(cfg.get("target_lufs", -16.0)),
        true_peak_dbtp=float(cfg.get("true_peak_dbtp", -1.5)),
        lra=float(cfg.get("lra", 11.0)),
        skip_tolerance_lu=float(cfg.get("skip_tolerance_lu", 0.5)),
        deess_enabled=bool(cfg.get("deess_enabled", True)),
        deess_intensity=float(cfg.get("deess_intensity", 0.4)),
        deess_max=float(cfg.get("deess_max", 0.5)),
        deess_freq=float(cfg.get("deess_freq", 0.5)),
        trim_silence_enabled=bool(cfg.get("trim_silence_enabled", True)),
        trim_silence_threshold_db=float(cfg.get("trim_silence_threshold_db", -38.0)),
        trim_silence_pad_start_sec=float(cfg.get("trim_silence_pad_start_sec", 0.05)),
        trim_silence_pad_end_sec=float(cfg.get("trim_silence_pad_end_sec", 0.08)),
        trim_silence_min_duration_sec=float(cfg.get("trim_silence_min_duration_sec", 0.02)),
        keep_backups=bool(cfg.get("keep_backups", True)),
        ffmpeg_path=str(cfg.get("ffmpeg_path", "") or ""),
        ffprobe_path=str(cfg.get("ffprobe_path", "") or ""),
    )


def _clean_tag_name(cfg: dict[str, Any]) -> str:
    raw = str(cfg.get("tag_name", "audio_normalized") or "audio_normalized").strip()
    # Anki tags cannot contain spaces or quotes.
    cleaned = re.sub(r'[\s"]+', "_", raw)
    return cleaned or "audio_normalized"


def on_note_will_be_added(col: Any, note: Any, deck_id: int) -> None:
    """Automatically normalize [sound:...] audio when a new note is added."""
    try:
        cfg = _get_config()
        if not cfg.get("auto_normalize_on_add", True):
            return

        audio_files = extract_audio_filenames(note.fields)
        if not audio_files:
            return

        media_dir_str = col.media.dir()
        if not media_dir_str:
            return
        media_dir = Path(media_dir_str)
        existing_files = [fname for fname in audio_files if (media_dir / fname).is_file()]
        if not existing_files:
            return

        settings = _settings_from_config(cfg)
        if not resolve_binary("ffmpeg", settings.ffmpeg_path):
            return

        index, backups = _profile_storage(media_dir)
        all_ok = True
        for fname in existing_files:
            res = normalize_audio_file(
                fname,
                media_dir=media_dir,
                settings=settings,
                index=index,
                backups=backups,
                force=False,
            )
            if not res.ok:
                all_ok = False

        index.save()

        if all_ok and cfg.get("tag_notes", True):
            tag_name = _clean_tag_name(cfg)
            if not note.has_tag(tag_name):
                note.add_tag(tag_name)
    except Exception:
        # Never block note creation if audio normalization encounters an unexpected error.
        pass


@dataclass
class BatchSummary:
    total_notes_scanned: int = 0
    total_files: int = 0
    processed_files: int = 0
    normalized_count: int = 0
    already_ok_count: int = 0
    cached_count: int = 0
    silent_count: int = 0
    error_count: int = 0
    tagged_notes: int = 0
    cancelled: bool = False
    errors: list[str] = field(default_factory=list)


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    if num_bytes < 1024 * 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    return f"{num_bytes / (1024 * 1024 * 1024):.2f} GB"


def _escape_anki_search_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


class AudioNormalizerDialog(QDialog):
    def __init__(
        self,
        parent: Any = None,
        selected_note_ids: Optional[list[int]] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Audio Loudness Normalizer")
        self.setMinimumWidth(520)

        self._selected_note_ids = list(selected_note_ids) if selected_note_ids else []
        self._running = False
        self._closed = False
        self._cancel_event = threading.Event()

        self._build_ui()
        self._load_state_into_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        # ffmpeg status warning (hidden when available)
        self.ffmpeg_warning = QLabel()
        self.ffmpeg_warning.setWordWrap(True)
        self.ffmpeg_warning.setStyleSheet(
            "QLabel { background: #4a2323; color: #ffd7d7; padding: 8px; border-radius: 6px; }"
        )
        self.ffmpeg_warning.hide()
        layout.addWidget(self.ffmpeg_warning)

        # 1. Scope selection
        scope_group = QGroupBox("What to normalize")
        scope_layout = QVBoxLayout(scope_group)
        scope_layout.setSpacing(8)

        self.radio_unnormalized = QRadioButton("All unnormalized audio (notes without tag)")
        self.radio_deck = QRadioButton("Specific deck")
        self.radio_all = QRadioButton("Entire collection (all notes)")
        self.radio_selected: Optional[QRadioButton] = None

        if self._selected_note_ids:
            self.radio_selected = QRadioButton(
                f"Selected notes in Browser ({len(self._selected_note_ids)} notes)"
            )
            scope_layout.addWidget(self.radio_selected)

        scope_layout.addWidget(self.radio_unnormalized)

        # Specific deck controls
        scope_layout.addWidget(self.radio_deck)
        self.deck_combo = QComboBox()
        self.deck_combo.setMinimumWidth(260)
        self.deck_only_unnormalized_cb = QCheckBox("Only unnormalized")
        self.deck_only_unnormalized_cb.setChecked(True)

        deck_opts_row = QHBoxLayout()
        deck_opts_row.setContentsMargins(24, 0, 0, 0)
        deck_opts_row.addWidget(self.deck_combo, 1)
        deck_opts_row.addWidget(self.deck_only_unnormalized_cb)
        scope_layout.addLayout(deck_opts_row)

        scope_layout.addWidget(self.radio_all)
        all_opts_row = QHBoxLayout()
        all_opts_row.setContentsMargins(24, 0, 0, 0)
        self.force_reencode_cb = QCheckBox(
            "Force re-process files already processed with current settings"
        )
        all_opts_row.addWidget(self.force_reencode_cb)
        scope_layout.addLayout(all_opts_row)

        if self.radio_selected is not None:
            self.radio_selected.setChecked(True)
        else:
            self.radio_unnormalized.setChecked(True)

        self.radio_unnormalized.toggled.connect(self._update_scope_controls)
        self.radio_deck.toggled.connect(self._update_scope_controls)
        self.radio_all.toggled.connect(self._update_scope_controls)
        if self.radio_selected is not None:
            self.radio_selected.toggled.connect(self._update_scope_controls)

        layout.addWidget(scope_group)

        # 2. Settings
        settings_group = QGroupBox("Settings")
        settings_layout = QVBoxLayout(settings_group)
        settings_layout.setSpacing(8)

        lufs_form = QFormLayout()
        lufs_row = QHBoxLayout()
        self.lufs_spin = QDoubleSpinBox()
        self.lufs_spin.setRange(-30.0, -5.0)
        self.lufs_spin.setSingleStep(0.5)
        self.lufs_spin.setDecimals(1)
        self.lufs_spin.setSuffix(" LUFS")
        lufs_hint = QLabel("(-16.0 LUFS recommended for speech / podcasts)")
        lufs_hint.setStyleSheet("color: gray;")
        lufs_row.addWidget(self.lufs_spin)
        lufs_row.addWidget(lufs_hint, 1)
        lufs_form.addRow("Target loudness:", lufs_row)
        settings_layout.addLayout(lufs_form)

        deess_row = QHBoxLayout()
        self.deess_cb = QCheckBox('Soften sharp "s" sounds (de-esser)')
        self.deess_spin = QDoubleSpinBox()
        self.deess_spin.setRange(0.05, 1.0)
        self.deess_spin.setSingleStep(0.05)
        self.deess_spin.setDecimals(2)
        self.deess_spin.setToolTip("De-esser intensity (0.30–0.50 is gentle and natural; higher can sound lispy)")
        deess_hint = QLabel("(0.40 = gentle)")
        deess_hint.setStyleSheet("color: gray;")
        self.deess_cb.toggled.connect(lambda checked: self.deess_spin.setEnabled(checked and not self._running))
        deess_row.addWidget(self.deess_cb)
        deess_row.addWidget(self.deess_spin)
        deess_row.addWidget(deess_hint, 1)
        settings_layout.addLayout(deess_row)

        trim_row = QHBoxLayout()
        self.trim_cb = QCheckBox("Trim silence at start & end")
        self.trim_thresh_spin = QDoubleSpinBox()
        self.trim_thresh_spin.setRange(-60.0, -15.0)
        self.trim_thresh_spin.setSingleStep(1.0)
        self.trim_thresh_spin.setDecimals(0)
        self.trim_thresh_spin.setSuffix(" dB")
        self.trim_thresh_spin.setToolTip(
            "Silence threshold in dB (lower = gentler/safer; higher = trims louder mic hiss)"
        )
        trim_hint = QLabel("(-38 dB recommended)")
        trim_hint.setStyleSheet("color: gray;")
        self.trim_cb.toggled.connect(
            lambda checked: self.trim_thresh_spin.setEnabled(checked and not self._running)
        )
        trim_row.addWidget(self.trim_cb)
        trim_row.addWidget(self.trim_thresh_spin)
        trim_row.addWidget(trim_hint, 1)
        settings_layout.addLayout(trim_row)

        self.auto_add_cb = QCheckBox("Automatically normalize new audio when notes are added")
        self.tag_notes_cb = QCheckBox('Tag processed notes with "audio_normalized"')
        self.keep_backups_cb = QCheckBox("Save original audio backups before modifying files")
        settings_layout.addWidget(self.auto_add_cb)
        settings_layout.addWidget(self.tag_notes_cb)
        settings_layout.addWidget(self.keep_backups_cb)

        backup_row = QHBoxLayout()
        self.backup_info_label = QLabel("Backups: 0 files")
        self.backup_info_label.setStyleSheet("color: gray;")
        self.open_backups_btn = QPushButton("Open Backups")
        self.restore_backups_btn = QPushButton("Restore Backups...")
        self.open_backups_btn.clicked.connect(self._on_open_backups)
        self.restore_backups_btn.clicked.connect(self._on_restore_backups)
        backup_row.addWidget(self.backup_info_label, 1)
        backup_row.addWidget(self.open_backups_btn)
        backup_row.addWidget(self.restore_backups_btn)
        settings_layout.addLayout(backup_row)

        layout.addWidget(settings_group)

        # 3. Progress & Status
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Ready.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.errors_box = QPlainTextEdit()
        self.errors_box.setReadOnly(True)
        self.errors_box.setMaximumHeight(110)
        self.errors_box.hide()
        layout.addWidget(self.errors_box)

        # 4. Action buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.start_btn = QPushButton("Normalize Audio")
        self.start_btn.setDefault(True)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.close_btn = QPushButton("Close")

        self.start_btn.clicked.connect(self._on_start)
        self.cancel_btn.clicked.connect(self._on_cancel)
        self.close_btn.clicked.connect(self.close)

        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.close_btn)
        layout.addLayout(btn_row)

    def _load_state_into_ui(self) -> None:
        cfg = _get_config()
        tag_name = _clean_tag_name(cfg)
        self.radio_unnormalized.setText(f'All unnormalized audio (notes without "{tag_name}" tag)')
        self.tag_notes_cb.setText(f'Tag processed notes with "{tag_name}"')

        self.lufs_spin.setValue(float(cfg.get("target_lufs", -16.0)))
        deess_on = bool(cfg.get("deess_enabled", True))
        self.deess_cb.setChecked(deess_on)
        self.deess_spin.setValue(max(0.05, min(1.0, float(cfg.get("deess_intensity", 0.4)))))
        self.deess_spin.setEnabled(deess_on)
        trim_on = bool(cfg.get("trim_silence_enabled", True))
        self.trim_cb.setChecked(trim_on)
        self.trim_thresh_spin.setValue(
            max(-60.0, min(-15.0, float(cfg.get("trim_silence_threshold_db", -38.0))))
        )
        self.trim_thresh_spin.setEnabled(trim_on)
        self.auto_add_cb.setChecked(bool(cfg.get("auto_normalize_on_add", True)))
        self.tag_notes_cb.setChecked(bool(cfg.get("tag_notes", True)))
        self.keep_backups_cb.setChecked(bool(cfg.get("keep_backups", True)))

        # Populate decks
        self.deck_combo.clear()
        if mw.col is not None:
            decks = sorted(
                mw.col.decks.all_names_and_ids(skip_empty_default=True, include_filtered=False),
                key=lambda d: d.name.lower(),
            )
            for d in decks:
                self.deck_combo.addItem(d.name, d.id)

        ffmpeg_bin = resolve_binary("ffmpeg", str(cfg.get("ffmpeg_path", "") or ""))
        if not ffmpeg_bin:
            self.ffmpeg_warning.setText(
                "ffmpeg was not found. Install it (e.g. `brew install ffmpeg`) or set `ffmpeg_path` "
                "in Tools -> Add-ons -> Audio Loudness Normalizer -> Config."
            )
            self.ffmpeg_warning.show()
            self.start_btn.setEnabled(False)
        else:
            self.ffmpeg_warning.hide()
            self.start_btn.setEnabled(True)

        self._refresh_backup_stats()
        self._update_scope_controls()

    def _refresh_backup_stats(self) -> None:
        if mw.col is None:
            self.backup_info_label.setText("Backups: unavailable")
            self.open_backups_btn.setEnabled(False)
            self.restore_backups_btn.setEnabled(False)
            return
        _, backups = _profile_storage(Path(mw.col.media.dir()))
        count, total_bytes = backups.stats()
        self.backup_info_label.setText(f"Backups: {count} files ({_format_bytes(total_bytes)})")
        self.open_backups_btn.setEnabled(backups.backup_dir.is_dir())
        self.restore_backups_btn.setEnabled(count > 0)

    def _update_scope_controls(self) -> None:
        deck_mode = self.radio_deck.isChecked()
        all_mode = self.radio_all.isChecked()
        self.deck_combo.setEnabled(deck_mode and not self._running and self.deck_combo.count() > 0)
        self.deck_only_unnormalized_cb.setEnabled(deck_mode and not self._running)
        self.force_reencode_cb.setEnabled(all_mode and not self._running)

    def _persist_ui_settings(self) -> dict[str, Any]:
        cfg = _get_config()
        cfg["target_lufs"] = round(float(self.lufs_spin.value()), 1)
        cfg["deess_enabled"] = bool(self.deess_cb.isChecked())
        cfg["deess_intensity"] = round(float(self.deess_spin.value()), 2)
        cfg["trim_silence_enabled"] = bool(self.trim_cb.isChecked())
        cfg["trim_silence_threshold_db"] = round(float(self.trim_thresh_spin.value()), 1)
        cfg["auto_normalize_on_add"] = bool(self.auto_add_cb.isChecked())
        cfg["tag_notes"] = bool(self.tag_notes_cb.isChecked())
        cfg["keep_backups"] = bool(self.keep_backups_cb.isChecked())
        _save_config(cfg)
        return cfg

    def _set_running(self, running: bool) -> None:
        self._running = running
        self.start_btn.setEnabled(not running)
        self.cancel_btn.setEnabled(running)
        self.close_btn.setEnabled(not running)
        self.radio_unnormalized.setEnabled(not running)
        self.radio_deck.setEnabled(not running)
        self.radio_all.setEnabled(not running)
        if self.radio_selected is not None:
            self.radio_selected.setEnabled(not running)
        self.lufs_spin.setEnabled(not running)
        self.deess_cb.setEnabled(not running)
        self.deess_spin.setEnabled(not running and self.deess_cb.isChecked())
        self.trim_cb.setEnabled(not running)
        self.trim_thresh_spin.setEnabled(not running and self.trim_cb.isChecked())
        self.auto_add_cb.setEnabled(not running)
        self.tag_notes_cb.setEnabled(not running)
        self.keep_backups_cb.setEnabled(not running)
        self.restore_backups_btn.setEnabled(not running)
        self._update_scope_controls()
        if not running:
            self._refresh_backup_stats()

    def _on_open_backups(self) -> None:
        if mw.col is None:
            return
        _, backups = _profile_storage(Path(mw.col.media.dir()))
        backups.backup_dir.mkdir(parents=True, exist_ok=True)
        openFolder(str(backups.backup_dir))

    def _on_restore_backups(self) -> None:
        if mw.col is None or self._running:
            return
        media_dir = Path(mw.col.media.dir())
        index, backups = _profile_storage(media_dir)
        count, total_bytes = backups.stats()
        if count == 0:
            showInfo("No backup files to restore.", parent=self)
            return

        reply = QMessageBox.question(
            self,
            "Restore Original Audio Backups",
            f"Restore {count} original audio file(s) ({_format_bytes(total_bytes)}) back into "
            "collection.media?\n\nThis will overwrite the normalized versions with your originals.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        restored = backups.restore_all(media_dir, index=index)
        self._refresh_backup_stats()
        showInfo(f"Restored {restored} original audio file(s).", parent=self)

    def _on_cancel(self) -> None:
        if self._running:
            self._cancel_event.set()
            self.cancel_btn.setEnabled(False)
            self.status_label.setText("Cancelling after active files finish...")

    def _on_start(self) -> None:
        if self._running or mw.col is None:
            return

        cfg = self._persist_ui_settings()
        if self.radio_selected is not None and self.radio_selected.isChecked():
            mode = "selected"
        elif self.radio_deck.isChecked():
            mode = "deck"
        elif self.radio_all.isChecked():
            mode = "all"
        else:
            mode = "unnormalized"

        deck_name = self.deck_combo.currentText()
        if mode == "deck" and not deck_name:
            showWarning("Please select a deck.", parent=self)
            return

        deck_only_unnormalized = self.deck_only_unnormalized_cb.isChecked()
        force_reencode = (mode == "all" and self.force_reencode_cb.isChecked()) or (
            mode == "deck" and not deck_only_unnormalized
        )
        selected_ids = list(self._selected_note_ids)

        self._cancel_event.clear()
        self.errors_box.clear()
        self.errors_box.hide()
        self.progress_bar.setRange(0, 0)  # pulsing while scanning notes
        self.status_label.setText("Scanning notes for audio references...")
        self._set_running(True)

        def run_op(col: Any) -> BatchSummary:
            return self._execute_batch(
                col=col,
                cfg=cfg,
                mode=mode,
                deck_name=deck_name,
                deck_only_unnormalized=deck_only_unnormalized,
                force_reencode=force_reencode,
                selected_note_ids=selected_ids,
            )

        QueryOp(parent=self, op=run_op, success=self._on_batch_success).failure(
            self._on_batch_failure
        ).run_in_background()

    def _emit_progress(self, fn: Any) -> None:
        def _safe() -> None:
            if not self._closed:
                fn()

        mw.taskman.run_on_main(_safe)

    def _execute_batch(
        self,
        col: Any,
        cfg: dict[str, Any],
        mode: str,
        deck_name: str,
        deck_only_unnormalized: bool,
        force_reencode: bool,
        selected_note_ids: list[int],
    ) -> BatchSummary:
        summary = BatchSummary()
        tag_name = _clean_tag_name(cfg)
        tag_notes = bool(cfg.get("tag_notes", True))
        settings = _settings_from_config(cfg)
        max_workers = max(1, min(16, int(cfg.get("max_workers", 6))))
        media_dir = Path(col.media.dir())
        index, backups = _profile_storage(media_dir)

        if mode == "selected":
            note_ids = selected_note_ids
        elif mode == "unnormalized":
            note_ids = list(col.find_notes(f"-tag:{tag_name}"))
        elif mode == "deck":
            escaped = _escape_anki_search_value(deck_name)
            query = f'deck:"{escaped}"'
            if deck_only_unnormalized:
                query += f" -tag:{tag_name}"
            note_ids = list(col.find_notes(query))
        else:
            note_ids = list(col.find_notes(""))

        summary.total_notes_scanned = len(note_ids)

        note_audio_entries: list[tuple[Any, list[str]]] = []
        unique_files: list[str] = []
        seen_files: set[str] = set()

        for nid in note_ids:
            if self._cancel_event.is_set():
                summary.cancelled = True
                return summary
            try:
                note = col.get_note(nid)
            except Exception:
                continue
            audio_files = extract_audio_filenames(note.fields)
            if not audio_files:
                continue
            existing = [fname for fname in audio_files if (media_dir / fname).is_file()]
            if not existing:
                continue
            note_audio_entries.append((note, existing))
            for fname in existing:
                if fname not in seen_files:
                    seen_files.add(fname)
                    unique_files.append(fname)

        summary.total_files = len(unique_files)
        if summary.total_files == 0:
            return summary

        self._emit_progress(
            lambda total=summary.total_files: self._on_scan_finished(total)
        )

        def _run_one(filename: str) -> Optional[FileResult]:
            if self._cancel_event.is_set():
                return None
            return normalize_audio_file(
                filename,
                media_dir,
                settings,
                index,
                backups,
                force_reencode,
            )

        results: dict[str, FileResult] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {}
            for fname in unique_files:
                if self._cancel_event.is_set():
                    summary.cancelled = True
                    break
                fut = pool.submit(_run_one, fname)
                future_map[fut] = fname

            for fut in as_completed(future_map):
                fname = future_map[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    res = FileResult(filename=fname, status="error", error=str(exc))

                if res is None:
                    summary.cancelled = True
                    continue

                results[fname] = res
                summary.processed_files += 1
                if res.status == "normalized":
                    summary.normalized_count += 1
                elif res.status == "already_ok":
                    summary.already_ok_count += 1
                elif res.status == "cached":
                    summary.cached_count += 1
                elif res.status == "skipped_silent":
                    summary.silent_count += 1
                else:
                    summary.error_count += 1
                    if len(summary.errors) < 50:
                        summary.errors.append(f"{fname}: {res.error or res.status}")

                if summary.processed_files % 25 == 0:
                    index.save()

                processed = summary.processed_files
                total = summary.total_files
                norm_cnt = summary.normalized_count
                ok_cnt = summary.already_ok_count + summary.cached_count
                err_cnt = summary.error_count
                self._emit_progress(
                    lambda p=processed, t=total, n=norm_cnt, o=ok_cnt, e=err_cnt: self._on_file_progress(
                        p, t, n, o, e
                    )
                )

                if self._cancel_event.is_set():
                    summary.cancelled = True
                    # Cancel pending futures that haven't started yet.
                    for pending in future_map:
                        pending.cancel()
                    break

        index.save()

        if tag_notes and results:
            notes_to_update = []
            for note, existing_files in note_audio_entries:
                if note.has_tag(tag_name):
                    continue
                if all(
                    (fname in results and results[fname].ok)
                    for fname in existing_files
                ):
                    note.add_tag(tag_name)
                    notes_to_update.append(note)

            if notes_to_update:
                col.update_notes(notes_to_update)
                summary.tagged_notes = len(notes_to_update)

        return summary

    def _on_scan_finished(self, total_files: int) -> None:
        self.progress_bar.setRange(0, max(1, total_files))
        self.progress_bar.setValue(0)
        self.status_label.setText(f"Found {total_files} unique audio file(s). Normalizing...")

    def _on_file_progress(
        self,
        processed: int,
        total: int,
        normalized: int,
        already_ok: int,
        errors: int,
    ) -> None:
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(processed)
        self.status_label.setText(
            f"Processed {processed} / {total} files • "
            f"Normalized: {normalized} • Already OK: {already_ok} • Errors: {errors}"
        )

    def _on_batch_success(self, summary: BatchSummary) -> None:
        self._set_running(False)
        if summary.total_files == 0:
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(1)
            self.status_label.setText(
                f"Scanned {summary.total_notes_scanned} note(s). No matching audio files to normalize."
            )
            return

        self.progress_bar.setRange(0, max(1, summary.total_files))
        self.progress_bar.setValue(summary.processed_files)

        prefix = "Cancelled." if summary.cancelled else "Done."
        parts = [
            f"{prefix} Processed {summary.processed_files} / {summary.total_files} file(s)",
            f"Normalized: {summary.normalized_count}",
            f"Already OK: {summary.already_ok_count + summary.cached_count}",
        ]
        if summary.silent_count:
            parts.append(f"Silent skipped: {summary.silent_count}")
        if summary.error_count:
            parts.append(f"Errors: {summary.error_count}")
        if summary.tagged_notes:
            parts.append(f"Notes tagged: {summary.tagged_notes}")
        self.status_label.setText(" • ".join(parts))

        if summary.errors:
            self.errors_box.setPlainText("\n".join(summary.errors))
            self.errors_box.show()

        if summary.tagged_notes > 0 and mw is not None:
            mw.reset()

    def _on_batch_failure(self, exc: Exception) -> None:
        self._set_running(False)
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.status_label.setText(f"Failed: {exc}")
        showWarning(f"Audio normalization failed:\n{exc}", parent=self)

    def closeEvent(self, event: Any) -> None:
        if self._running:
            self._cancel_event.set()
            event.ignore()
            self.status_label.setText("Waiting for active ffmpeg tasks to finish cancelling...")
            return
        self._closed = True
        self._persist_ui_settings()
        super().closeEvent(event)


def open_normalizer_dialog(
    parent: Any = None,
    selected_note_ids: Optional[list[int]] = None,
) -> None:
    if mw is None or mw.col is None:
        showInfo("Please open an Anki profile first.", parent=parent or mw)
        return
    dlg = AudioNormalizerDialog(parent or mw, selected_note_ids=selected_note_ids)
    dlg.exec()
    _sync_menu_state()


def _toggle_auto_normalize(checked: bool) -> None:
    cfg = _get_config()
    cfg["auto_normalize_on_add"] = bool(checked)
    _save_config(cfg)
    state = "enabled" if checked else "disabled"
    tooltip(f"Auto-normalize new audio {state}")


def _on_config_updated(new_config: dict[str, Any]) -> None:
    merged = dict(DEFAULT_CONFIG)
    if isinstance(new_config, dict):
        merged.update(new_config)
    _sync_menu_state(merged)


def _on_browser_menus_did_init(browser: Any) -> None:
    menu = getattr(getattr(browser, "form", None), "menuEdit", None)
    if menu is None:
        return
    action = QAction("Normalize Selected Notes' Audio...", browser)
    action.triggered.connect(lambda: _normalize_selected_in_browser(browser))
    menu.addAction(action)


def _normalize_selected_in_browser(browser: Any) -> None:
    note_ids = list(browser.selected_notes())
    if not note_ids:
        showInfo("Select one or more notes in the Browser first.", parent=browser)
        return
    open_normalizer_dialog(parent=browser, selected_note_ids=note_ids)


def _setup_menus() -> None:
    global _auto_action
    if mw is None or getattr(mw, "form", None) is None:
        return

    open_action = QAction("Audio Loudness Normalizer...", mw)
    open_action.triggered.connect(lambda: open_normalizer_dialog(mw))
    mw.form.menuTools.addAction(open_action)

    _auto_action = QAction("Auto-Normalize New Audio", mw)
    _auto_action.setCheckable(True)
    _auto_action.toggled.connect(_toggle_auto_normalize)
    mw.form.menuTools.addAction(_auto_action)

    _sync_menu_state()


anki_hooks.note_will_be_added.append(on_note_will_be_added)
gui_hooks.browser_menus_did_init.append(_on_browser_menus_did_init)

if mw is not None and mw.addonManager is not None:
    mw.addonManager.setConfigUpdatedAction(__name__, _on_config_updated)

_setup_menus()
