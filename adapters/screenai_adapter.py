"""Opt-in local ScreenAI OCR. No network, no implicit runtime install or fallback."""
from __future__ import annotations
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import struct
import sys
import threading
import time
from adapters.json_worker_session import JsonWorkerSessionBase

ROOT = Path(__file__).resolve().parent.parent
VERSION = (153, 8)

def supported_platform():
    system, machine = platform.system(), platform.machine().lower()
    return (system == 'Darwin' and machine in {'arm64','aarch64','x86_64','amd64'}) or (system in {'Linux','Windows'} and machine in {'x86_64','amd64'})

def _libraries():
    return {'Darwin': ('libchromescreenai.so','libchromescreenai.dylib'), 'Linux': ('libchromescreenai.so',), 'Windows': ('chrome_screen_ai.dll',)}.get(platform.system(), ())

def _roots():
    explicit = os.environ.get('NOVEL_FORMATTER_SCREENAI_RESOURCES')
    if explicit:
        yield Path(explicit).expanduser(); return
    home = Path.home()
    yield ROOT / '.ocr-runtimes' / 'screenai' / 'resources'
    yield ROOT / '.ocr-runtimes' / 'screenai'
    yield persistent_resource_dir()
    if platform.system() == 'Darwin':
        bases = [home/'Library/Application Support/Google/Chrome', home/'Library/Application Support/Chromium']
    elif platform.system() == 'Windows':
        bases = [Path(os.environ.get('LOCALAPPDATA', str(home/'AppData/Local')))/'Google/Chrome/User Data']
    else:
        bases = [home/'.config/google-chrome',home/'.config/chromium']
    for base in bases:
        for component in ('screen_ai','ScreenAI'):
            yield from sorted((base/component).glob('*'), reverse=True)

def persistent_resource_dir():
    home=Path.home()
    if platform.system()=='Darwin': base=home/'Library/Application Support/NovelFormatter'
    elif platform.system()=='Windows': base=Path(os.environ.get('LOCALAPPDATA',str(home/'AppData/Local')))/'NovelFormatter'
    else: base=Path(os.environ.get('XDG_DATA_HOME',str(home/'.local/share')))/'novel-formatter'
    return base/'ScreenAI'/'153.8'/'resources'

def _magic_matches(path):
    """Reject foreign binaries and CPU architecture mismatches before dlopen."""
    machine=platform.machine().lower(); arm=machine in {'arm64','aarch64'}
    try:
        with path.open('rb') as f:
            header=f.read(64); magic=header[:4]
            if platform.system()=='Darwin':
                expected=0x0100000c if arm else 0x01000007
                if magic in (b'\xcf\xfa\xed\xfe',b'\xfe\xed\xfa\xcf'):
                    endian='<' if magic==b'\xcf\xfa\xed\xfe' else '>'
                    return struct.unpack_from(endian+'I',header,4)[0]==expected
                if magic in (b'\xca\xfe\xba\xbe',b'\xbe\xba\xfe\xca',b'\xca\xfe\xba\xbf',b'\xbf\xba\xfe\xca'):
                    endian='>' if magic[:1]==b'\xca' else '<'; entry_size=32 if magic in (b'\xca\xfe\xba\xbf',b'\xbf\xba\xfe\xca') else 20
                    count=struct.unpack_from(endian+'I',header,4)[0]
                    if not 1<=count<=32:return False
                    f.seek(8);data=f.read(count*entry_size)
                    return len(data)==count*entry_size and any(struct.unpack_from(endian+'I',data,i*entry_size)[0]==expected for i in range(count))
                return False
            if platform.system()=='Windows':
                if magic[:2]!=b'MZ':return False
                f.seek(struct.unpack_from('<I',header,60)[0]);pe=f.read(6)
                return pe[:4]==b'PE\0\0' and struct.unpack_from('<H',pe,4)[0]==0x8664
            return magic==b'\x7fELF' and header[4:6]==b'\x02\x01' and struct.unpack_from('<H',header,18)[0]==62
    except (OSError,struct.error,IndexError):return False

def resolve_resources():
    if not supported_platform(): raise RuntimeError('ScreenAI: 当前 CPU/系统未支持；Mac 请使用原生 arm64 或 x86_64 Python。')
    for root in _roots():
        for r in (root,root/'resources',root/'engine/resources'):
            lib=next((r/x for x in _libraries() if (r/x).is_file() and _magic_matches(r/x)),None)
            if not lib or not _magic_matches(lib): continue
            manifest=r/'files_list_ocr.txt'
            if not manifest.is_file(): continue
            names=[x.strip() for x in manifest.read_text(encoding='utf-8').splitlines() if x.strip()]
            if not names: continue
            resolved=r.resolve()
            if all((resolved/x).resolve().is_relative_to(resolved) and (resolved/x).is_file() and (resolved/x).stat().st_size>0 for x in names): return resolved
    raise RuntimeError('缺少本平台 ScreenAI 153.8 完整本地资源。请在 OCR 识别中选择 ScreenAI 并确认下载，或设置 NOVEL_FORMATTER_SCREENAI_RESOURCES；不会静默下载或切换到其他 OCR。')

def runtime_identity():
    try:
        root=resolve_resources(); lib=next(root/x for x in _libraries() if (root/x).is_file() and _magic_matches(root/x))
        h=hashlib.sha256(); h.update(str(root).encode()); h.update(str(lib.stat().st_mtime_ns).encode())
        h.update((root/'files_list_ocr.txt').read_bytes())
        for name in (root/'files_list_ocr.txt').read_text().splitlines():
            if name.strip():
                st=(root/name.strip()).stat(); h.update(f'{name}:{st.st_size}:{st.st_mtime_ns}'.encode())
        for file in [Path(__file__), ROOT/'adapters/screenai_worker.py', ROOT/'adapters/screenai_page_order.py', ROOT/'adapters/screenai_runtime_page.py', ROOT/'adapters/column_ocr_adapter.py', ROOT/'core/native_first_pass_recovery.py', ROOT/'adapters/screenai_ruby_geometry.py', ROOT/'adapters/screenai_installer.py', ROOT/'engine/column_sentence_reflow.py', ROOT/'engine/multi_ocr_structure_prewarm.py', *sorted((ROOT/'adapters/screenai_native_runtime').glob('*.py'))]: h.update(file.read_bytes())
        h.update(('clean='+os.environ.get('NOVEL_FORMATTER_SCREENAI_CLEAN_PAGE','1')+';retry='+os.environ.get('NOVEL_FORMATTER_SCREENAI_RETRY_MISSING','promote')).encode())
        return h.hexdigest()
    except (OSError, RuntimeError, StopIteration): return 'missing'

def _python(root):
    explicit=os.environ.get('NOVEL_FORMATTER_SCREENAI_PYTHON')
    if explicit: return explicit
    local_env=ROOT/'.ocr-runtimes'/'screenai'/'python'
    local_python=local_env/('Scripts/python.exe' if platform.system()=='Windows' else 'bin/python')
    if local_python.is_file(): return str(local_python)
    for parent in (root,root.parent,root.parent.parent):
        for relative in ('.venv/bin/python','.venv/Scripts/python.exe'):
            if (parent/relative).is_file(): return str(parent/relative)
    return sys.executable

class ScreenAISession(JsonWorkerSessionBase):
    def __init__(self, *, cancel_check=None, verbose=True):
        super().__init__(cancel_check=cancel_check,verbose=verbose,worker_label='ScreenAI')
        self.device='cpu'
        self.performance={'pages':0,'image_and_native_seconds':0.0,'native_performocr_seconds':0.0,'decode_geometry_seconds':0.0,'roundtrip_seconds':0.0}
    def __enter__(self):
        self._stderr_stop.clear()
        self._stderr_lines.clear()
        root=resolve_resources()
        env=dict(os.environ,PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PIP_NO_INDEX='1')
        from adapters.subprocess_watchdog import isolated_process_kwargs
        self.proc=subprocess.Popen([_python(root),'-u',str(ROOT/'adapters/screenai_worker.py'),str(root)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8',env=env,bufsize=1,**isolated_process_kwargs())
        self._stderr_thread=threading.Thread(target=self._drain_stderr,args=(self.proc.stderr,),daemon=True); self._stderr_thread.start()
        try:
            r=self._read_response(timeout=120)
            if not r.get('ok') or r.get('version')!=list(VERSION): raise RuntimeError(r.get('error') or 'ScreenAI 版本不符')
        except BaseException:
            self.close(force=True); raise
        return self
    def iter_recognize(self,image_paths,*,on_wait=None):
        total=len(image_paths)
        for i,path in enumerate(image_paths):
            if self.cancel_check and self.cancel_check(): break
            self._request_id+=1
            try:
                started=time.perf_counter()
                self.proc.stdin.write(json.dumps({'id':self._request_id,'path':str(path)},ensure_ascii=True)+'\n');self.proc.stdin.flush()
                result=self._read_response(on_wait=(lambda:on_wait(i,total)) if on_wait else None)
                if result.get('id')!=self._request_id: raise RuntimeError('ScreenAI 请求 ID 不匹配')
            except BaseException as exc:
                self.close(force=True)
                from adapters.subprocess_watchdog import ProcessCancelled
                if isinstance(exc, ProcessCancelled): return
                raise
            if result.get('ok'):
                self.performance['pages']+=1
                self.performance['roundtrip_seconds']+=time.perf_counter()-started
                for key in ('image_and_native_seconds','native_performocr_seconds','decode_geometry_seconds'):
                    self.performance[key]+=float(result.get('timing',{}).get(key,0))
            yield str(path),result.get('blocks') if result.get('ok') else None,result.get('error') if not result.get('ok') else None

def check_runtime():
    with ScreenAISession(verbose=False): pass

def runtime_status(*,deep=False):
    try:
        resources = resolve_resources()
        from adapters.screenai_installer import dependency_status
        dependencies_ready, dependency_detail = dependency_status()
        if not dependencies_ready:
            return dependency_detail
        if deep:
            check_runtime()
            return 'ScreenAI · 本地加载通过'
        return f'ScreenAI 本地资源与依赖可用 · {resources}'
    except Exception as e: return str(e)

def configured_page_workers():
    """Explicit opt-in; keep default one model instance on all platforms."""
    value=os.environ.get('NOVEL_FORMATTER_SCREENAI_WORKERS','1').strip()
    return int(value) if value in {'1','2','4'} else 1


def _bounded_page_workers(n):
    """A 4 GiB Linux cgroup cannot safely hold four independent native models."""
    if platform.system()=='Linux' and n>2:
        try:
            limit=Path('/sys/fs/cgroup/memory.max').read_text().strip()
            if limit!='max' and int(limit)<=6*1024**3:return 2
        except (OSError,ValueError):pass
    return n


def _run_page_with_restart(session,path,page_runner):
    """Retry the SAME page once after native worker death, never skip it."""
    def invoke():
        result=page_runner(session,path)
        if result is None and not (session.cancel_check and session.cancel_check()):
            raise RuntimeError(f'ScreenAI 未返回页面: {path}')
        if result is not None and result[2]:raise RuntimeError(str(result[2]))
        return result
    try:return invoke()
    except (RuntimeError,OSError) as exc:
        if session.cancel_check and session.cancel_check():return None
        session.close(force=True)
        if session.verbose:print(f'ScreenAI 原生进程异常，重新加载并重试当前页: {Path(path).name}: {str(exc)[:180]}')
        session.__enter__()
        try:return invoke()
        except (RuntimeError,OSError) as second:
            raise RuntimeError(f'ScreenAI 当前页重试失败，停止识别以防漏页: {path}: {second}') from exc


def iter_page_recognize(paths, cancel_check=None, *, verbose=True, workers=None, page_runner=None):
    """Bounded native workers, yielding pages in input order, never dropping a page.

    Whole-page route only. Single-column/reusable recognition stays serial.
    Each native library lives in its own process; do not share a DLL instance.
    """
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    paths=list(paths)
    n=min(len(paths), configured_page_workers() if workers is None else max(1,min(4,int(workers))))
    n=_bounded_page_workers(n)
    if n<=1:
        with ScreenAISession(cancel_check=cancel_check,verbose=verbose) as session:
            if page_runner is None:
                yield from session.iter_recognize(paths)
            else:
                for path in paths:
                    if cancel_check and cancel_check():break
                    result=_run_page_with_restart(session,path,page_runner)
                    if result is None:break
                    yield result
            if verbose: print('ScreenAI 性能统计: '+json.dumps(session.performance,ensure_ascii=False))
        return
    stop=threading.Event()
    def cancelled():return stop.is_set() or bool(cancel_check and cancel_check())
    with ExitStack() as stack:
        sessions=[stack.enter_context(ScreenAISession(cancel_check=cancelled,verbose=False)) for _ in range(n)]
        executor=ThreadPoolExecutor(max_workers=n,thread_name_prefix='screenai-page')
        futures={}
        def submit(index):
            session=sessions[index % n]
            return executor.submit(lambda: _run_page_with_restart(session,paths[index],page_runner) if page_runner is not None else next(session.iter_recognize([paths[index]]),None))
        try:
            for index in range(n):futures[index]=submit(index)
            for index,path in enumerate(paths):
                if cancelled():break
                result=futures.pop(index).result()
                if result is None:
                    if cancelled():break
                    raise RuntimeError('ScreenAI worker 未返回该页')
                if result[0]!=str(path):raise RuntimeError('ScreenAI 并行页序不匹配')
                if index+n<len(paths) and not cancelled():futures[index+n]=submit(index+n)
                yield result
        finally:
            stop.set()
            for future in futures.values():future.cancel()
            executor.shutdown(wait=True,cancel_futures=True)
        if verbose:
            stats={key:sum(session.performance[key] for session in sessions) for key in sessions[0].performance}
            stats['workers']=n
            print('ScreenAI 性能统计: '+json.dumps(stats,ensure_ascii=False))


def run(verbose=True, **kwargs):
    from adapters.ocr_engine_common import run_ocr_engine
    from adapters.ocr_profiles import normalize_ocr_mode
    independent_page=bool(kwargs.pop("independent_page",False))
    if independent_page:
        kwargs.update(retain_native_page_evidence=True, filter_running_headers=False)
    vertical=normalize_ocr_mode(kwargs.get('ocr_mode','ja_vertical'))=='ja_vertical'
    def worker(paths,cancel_check):
        if independent_page or not vertical:
            yield from iter_page_recognize(paths,cancel_check,verbose=verbose)
            return
        from adapters.screenai_runtime_page import recognize_runtime_page
        # Clean-page transport is independently selectable; no shared recognizer changes.
        clean=os.environ.get('NOVEL_FORMATTER_SCREENAI_CLEAN_PAGE','1')=='1'
        retry_mode=os.environ.get('NOVEL_FORMATTER_SCREENAI_RETRY_MISSING','promote').strip().lower()
        if retry_mode not in ('off','evidence','promote'):raise ValueError('invalid ScreenAI retry mode')
        def runner(session,path):
            return recognize_runtime_page(session,path,clean=clean,retry_mode=retry_mode)
        yield from iter_page_recognize(paths,cancel_check,verbose=verbose,page_runner=runner)
    return run_ocr_engine(worker,source_engine='screen_ai',verbose=verbose,**kwargs)
