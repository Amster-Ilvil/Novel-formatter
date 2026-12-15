"""Export one AI-facing ZIP while retaining its immutable original locally.

No local path or extra snapshot is added to the AI package. The native compact
protocol remains the authority for ticket, image and writeback verification.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path


def _manifest(path, name):
    with zipfile.ZipFile(path) as z:
        if z.getinfo(name).file_size > 1024 * 1024:
            raise ValueError('工作区清单超过安全限制')
        return z.read(name)


def _workspace_digest(path):
    raw = _manifest(path, 'manifest.json')
    obj = json.loads(raw)
    if obj.get('schema') != 'nf_full_page_review_v1' or obj.get('reference_included') is not False:
        raise ValueError('不是原生无电子版参照的工作区')
    return hashlib.sha256(raw).hexdigest()


def _file_digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _cache_path(cache_dir, digest, batch_digest):
    if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
        raise ValueError('工作区哈希无效')
    return Path(cache_dir) / digest / batch_digest / 'original.zip' 


def find_locked_workspace(batch, cache_dir):
    from .compact_ai import SCHEMA
    obj = json.loads(_manifest(batch, 'batch_manifest.json'))
    if obj.get('schema') != SCHEMA or obj.get('reference_included') is not False:
        raise ValueError('不是原生精简 AI 裁决包')
    digest = obj.get('workspace_manifest_sha256')
    path = _cache_path(cache_dir, digest, _file_digest(batch))
    if not path.is_file():
        return None
    if _workspace_digest(path) != digest:
        raise ValueError('本地锁定工作区清单哈希不匹配')
    return path


def _exclusive_copy(source, dest):
    stream = Path(dest).open('xb')
    try:
        with stream, Path(source).open('rb') as src:
            shutil.copyfileobj(src, stream)
    except BaseException:
        Path(dest).unlink(missing_ok=True)
        raise


def export_from_workspace(workspace, output, cache_dir):
    """Retain a lock for the exact outgoing package, not only its OCR hash.

    A new glyph audit may change the AI evidence without changing the native
    workspace manifest. Keying by outgoing ZIP hash prevents stale reuse.
    No user-facing package is published until its local lock is retained.
    """
    from engine.full_review_workspace import compact_batch_zip
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    digest = _workspace_digest(workspace)
    with tempfile.TemporaryDirectory(prefix='nf-standalone-batch-') as temp:
        batch = Path(temp) / 'ai.zip'
        report = compact_batch_zip(workspace, batch)
        locked = _cache_path(cache_dir, digest, _file_digest(batch))
        if output.resolve() == locked.resolve():
            raise ValueError('裁决包不能覆盖本地锁定快照')
        locked.parent.mkdir(parents=True, exist_ok=True)
        try:
            _exclusive_copy(workspace, locked)
        except FileExistsError:
            if _workspace_digest(locked) != digest:
                raise ValueError('已存在的本地锁定快照不匹配，请勿覆盖')
        if find_locked_workspace(batch, cache_dir) != locked:
            raise ValueError('独立裁决包的本地锁定关联失败')
        _exclusive_copy(batch, output)
    return {**report, 'locked_workspace': str(locked), 'ai_package': str(output)}


def export_standalone_zip(documents, output, *, cache_dir, fusion_target, local_project=None, prepare_local=True, manual_headings=None):
    from engine.full_review_workspace import export_zip
    if Path(output).exists():
        raise FileExistsError(output)
    if fusion_target is None:
        raise ValueError('出版级裁决需要锁定融合快照')
    with tempfile.TemporaryDirectory(prefix='nf-standalone-review-') as temp:
        original = Path(temp) / 'original.zip'
        export_zip(documents, original, fusion_target=fusion_target,
                   local_project=local_project, prepare_local=prepare_local, manual_headings=manual_headings)
        return export_from_workspace(original, output, cache_dir)
