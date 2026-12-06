"""Private offline subprocess. Inputs are locally rendered PNGs, not AI paths."""
from pathlib import Path
import json, sys, time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
    engine,root,req,out=sys.argv[1:];root=Path(root);requests=json.loads(Path(req).read_text(encoding='utf-8'));models={}
    if engine=='manga_48px':
        # Check the exact assets first; never fall through to downloader on error.
        import adapters.manga_48px_runtime as rt
        for name,digest in [('ocr_ar_48px.ckpt',rt.MODEL_SHA256),('alphabet-all-v7.txt',rt.DICT_SHA256)]:
            p=root/name
            if not p.is_file() or rt._sha256(p)!=digest:raise RuntimeError('missing or invalid local 48px asset: '+name)
        for name,digest in [('model_48px.py',rt.UPSTREAM_MODEL_SOURCE_SHA),('xpos_relative_position.py',rt.UPSTREAM_XPOS_SOURCE_SHA)]:
            p=root/'upstream-source'/name
            if not p.is_file() or rt._git_blob_sha(p)!=digest:raise RuntimeError('missing or invalid local 48px source: '+name)
        # Further guard the existing loader's download routes, even on a race.
        def refuse(*a,**kw):raise RuntimeError('rescue worker forbids network download')
        def local_download(urls,destination,*,sha256,**kw):
            if not destination.is_file() or rt._sha256(destination)!=sha256:refuse()
            return destination
        def local_source(raw_url,blob_api_url,destination,*,expected_blob_sha,**kw):
            if not destination.is_file() or rt._git_blob_sha(destination)!=expected_blob_sha:refuse()
            return destination
        rt._download=local_download;rt._download_github_text=local_source
        from adapters.manga_48px_worker import Recognizer
        from adapters.manga_48px_adapter import _decode_cap_for_expected
        recognizer=Recognizer(root)
    elif engine=='ndlocr_lite':
        import os, cv2,yaml
        from adapters.ndlocr_lite_worker import _pick_model,_install_ort_provider_policy
        src=root/'src';sys.path.insert(0,str(src));_install_ort_provider_policy(root);from parseq import PARSEQ
        chars=list(yaml.safe_load((src/'config/NDLmoji.yaml').read_text(encoding='utf-8'))['model']['charset_train']);weights=Path(os.environ.get('NOVEL_FORMATTER_CLOUD_NDL_MODEL_DIR') or src/'model')
    else:raise ValueError('unsupported rescue engine')
    with Path(out).open('w',encoding='utf-8') as f:
        for q in requests:
            t=time.monotonic();r={'id':q['id']}
            try:
                if engine=='manga_48px':
                    a=recognizer.recognize([q['path']],max_seq_length=_decode_cap_for_expected(q['expected_chars']))[0];r.update(text=a['text'],confidence=a['confidence'])
                else:
                    bucket=q['bucket']
                    if bucket not in (30,50,100):raise ValueError('invalid PARSeq bucket')
                    if bucket not in models:models[bucket]=PARSEQ(str(_pick_model(weights,str(bucket))),chars)
                    r.update(text=models[bucket].read(cv2.imread(q['path'])),confidence=None)
            except Exception as exc:r['error']=str(exc)
            r['seconds']=time.monotonic()-t;f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush()
if __name__=='__main__':main()
