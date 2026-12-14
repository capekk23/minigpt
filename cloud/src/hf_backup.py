"""Asynchronous atomic checkpoint backup and restore for private HuggingFace model repos."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
from pathlib import Path


def _get_hf_api(token: str | None, api=None):
    if api is not None:
        return api
    from huggingface_hub import HfApi
    return HfApi(token=token)


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


class HFBackupManager:
    """Stages checkpoint snapshots atomically and uploads them asynchronously to a private HF repo."""

    def __init__(
        self,
        repo_id: str,
        token: str | None = None,
        local_stage_dir: Path | str | None = None,
        api=None,
    ):
        self.repo_id = repo_id.strip()
        if not self.repo_id:
            raise ValueError('repo_id must be a non-empty "<owner>/<repo>" string.')
        self._token = token if token is not None else os.environ.get('HF_TOKEN')
        self._api = api
        self._stage_root = Path(local_stage_dir) if local_stage_dir is not None else Path(tempfile.gettempdir()) / 'minigpt_hf_stage'
        self._repo_ensured = False

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._worker: threading.Thread | None = None
        self._in_flight = False
        self._pending: tuple[Path, str] | None = None
        self.last_error: str | None = None
        self.completed_uploads: int = 0
        self._seq = 0

    def _client(self):
        if self._api is None:
            self._api = _get_hf_api(self._token)
        return self._api

    def ensure_repo(self) -> None:
        """Create the target HuggingFace model repository as private if it does not exist."""
        if self._repo_ensured:
            return
        client = self._client()
        client.create_repo(repo_id=self.repo_id, repo_type='model', private=True, exist_ok=True)
        self._repo_ensured = True

    def atomic_stage_files(self, files: dict[str, Path]) -> Path:
        """Snapshot local files into an isolated staging directory via hardlink or copy."""
        with self._lock:
            self._seq += 1
            seq = self._seq
        self._stage_root.mkdir(parents=True, exist_ok=True)
        stage_dir = self._stage_root / f'snap_{os.getpid()}_{seq}'
        stage_dir.mkdir(parents=True, exist_ok=True)
        staged = 0
        try:
            for remote_name, local_path in files.items():
                src = Path(local_path)
                if not src.exists():
                    continue
                rel = Path(remote_name.lstrip('/'))
                dst = stage_dir / rel
                _link_or_copy(src, dst)
                staged += 1
            if staged == 0:
                raise FileNotFoundError('No existing files to stage for HF backup.')
        except Exception:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise
        return stage_dir

    def _run_worker(self) -> None:
        while True:
            with self._lock:
                if self._pending is None:
                    self._in_flight = False
                    self._cond.notify_all()
                    return
                stage_dir, commit_msg = self._pending
                self._pending = None
                self._in_flight = True

            try:
                self.ensure_repo()
                client = self._client()
                client.upload_folder(
                    folder_path=str(stage_dir),
                    repo_id=self.repo_id,
                    repo_type='model',
                    commit_message=commit_msg,
                )
                with self._lock:
                    self.completed_uploads += 1
                    self.last_error = None
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self.last_error = f'{type(exc).__name__}: {exc}'
                print(f'[HF backup] warning: upload failed ({self.last_error})', flush=True)
            finally:
                shutil.rmtree(stage_dir, ignore_errors=True)

    def upload_async(self, files: dict[str, Path], commit_message: str) -> bool:
        """Stage files immediately and enqueue a background upload, coalescing superseded snapshots."""
        stage_dir = self.atomic_stage_files(files)
        with self._lock:
            if self._pending is not None:
                old_dir, _ = self._pending
                shutil.rmtree(old_dir, ignore_errors=True)
            self._pending = (stage_dir, commit_message)
            if not self._in_flight:
                self._in_flight = True
                self._worker = threading.Thread(target=self._run_worker, daemon=True)
                self._worker.start()
        return True

    def flush(self, timeout: float | None = None) -> bool:
        """Block until active and pending uploads finish; return True if idle before timeout."""
        with self._cond:
            return self._cond.wait_for(
                lambda: not self._in_flight and self._pending is None,
                timeout=timeout,
            )


def restore_from_hf(
    repo_id: str,
    target_dir: Path | str,
    token: str | None = None,
    api=None,
) -> Path:
    """Download checkpoint_last.pt, config, tokenizer, and optional artifacts from a private HF repo."""
    resolved_token = token if token is not None else os.environ.get('HF_TOKEN')
    client = _get_hf_api(resolved_token, api=api)
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    required = ('checkpoint_last.pt', 'nastaveni.toml', 'tokenizer.json')
    optional = ('model.pt', 'prubeh.txt')

    for fname in required:
        client.hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type='model',
            local_dir=str(out_dir),
        )
    for fname in optional:
        try:
            client.hf_hub_download(
                repo_id=repo_id,
                filename=fname,
                repo_type='model',
                local_dir=str(out_dir),
            )
        except Exception:  # noqa: BLE001
            pass

    return out_dir
