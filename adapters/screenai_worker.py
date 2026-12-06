"""ScreenAI worker: isolate native ABI failures from Qt. JSONL stdout only."""
from __future__ import annotations
import json, sys, math, os, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))

def quad(rect, sx, sy, width, height):
    # Native x/y/w/h are retained untouched in the evidence sidecar. Use the
    # native axis-aligned rect for page projection; do not invent glyph pixels.
    x,y,w,h=(float(rect.get(k,0)) for k in ('x','y','width','height'))
    if not all(map(math.isfinite,(x,y,w,h))) or min(w,h)<=0: return None
    x0,y0=max(0,min(width,x*sx)),max(0,min(height,y*sy))
    x1,y1=max(0,min(width,(x+w)*sx)),max(0,min(height,(y+h)*sy))
    if x1<=x0 or y1<=y0:return None
    return [[x0,y0],[x1,y0],[x1,y1],[x0,y1]]

def annotation_blocks(annotation,original_size,processed_size):
    width,height=original_size; pw,ph=processed_size
    if min(width,height,pw,ph)<=0:raise ValueError('invalid image size')
    sx,sy=width/pw,height/ph
    from adapters.screenai_ruby_geometry import page_ruby_evidence
    lines=annotation.get('lines',[])
    ruby_evidence=page_ruby_evidence(lines)
    blocks=[]
    for line_index,line in enumerate(lines):
        text=line.get('utf8_string','') or ''.join(w.get('utf8_string','') for w in line.get('words',[]))
        if not text.strip():continue
        box=quad(line.get('bounding_box',{}),sx,sy,width,height)
        if box is None:continue
        # Copy only the modified containers; bounding boxes and scalars are read-only.
        native=dict(line)
        native['words']=[{**word, **({'symbols':[dict(symbol) for symbol in word['symbols']]} if 'symbols' in word else {})} for word in line.get('words',[])]
        if 'words' not in line: native.pop('words', None)
        for word in native.get('words',[]):
            word['input_box']=quad(word.get('bounding_box',{}),sx,sy,width,height)
            for symbol in word.get('symbols',[]):symbol['input_box']=quad(symbol.get('bounding_box',{}),sx,sy,width,height)
        conf=float(line.get('confidence',0))
        blocks.append({'text':text,'confidence':max(0,min(1,conf)) if math.isfinite(conf) else 0,'box':box,'recognizer':'screen_ai','direction':line.get('direction',''),'screenai_native':native,'screenai_input_size':list(original_size),'screenai_processed_size':list(processed_size),'screenai_version':'153.8'})
        if line_index in ruby_evidence:
            blocks[-1]['screenai_ruby_geometry_evidence']=ruby_evidence[line_index]
    return blocks

def main():
    # Native library may log to stdout; preserve the protocol file descriptor.
    protocol=os.fdopen(os.dup(sys.stdout.fileno()),'w',encoding='utf-8',buffering=1)
    os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    def send(obj):protocol.write(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n');protocol.flush()
    try:
        from PIL import Image
        from google.protobuf.json_format import MessageToDict
        from adapters.screenai_native_runtime.native import ScreenAINative
        from adapters.screenai_native_runtime.chrome_screen_ai_pb2 import VisualAnnotation
        model=ScreenAINative(Path(sys.argv[1]))
        if model.version!=(153,8):raise RuntimeError(f'需要 ScreenAI 153.8，实际 {model.version}')
        if not model.init_ocr() or model.missing_model_files:raise RuntimeError(f'初始化失败或资源不完整：{model.missing_model_files}')
        send({'ok':True,'version':list(model.version)})
    except Exception as exc:send({'ok':False,'error':str(exc)});return 1
    for line in sys.stdin:
        req={}
        try:
            req=json.loads(line)
            if req.get('command')=='close':break
            started=time.perf_counter()
            with Image.open(req['path']) as im:
                original=im.size;raw,processed=model.perform_ocr_image(im)
            if model.missing_model_files:raise RuntimeError(f'缺失资源：{model.missing_model_files}')
            inference_done=time.perf_counter()
            msg=VisualAnnotation();msg.ParseFromString(raw)
            ann=MessageToDict(msg,preserving_proto_field_name=True)
            blocks=annotation_blocks(ann,original,processed)
            send({'id':req['id'],'ok':True,'blocks':blocks,'timing':{'image_and_native_seconds':inference_done-started,'native_performocr_seconds':model.last_performocr_seconds,'decode_geometry_seconds':time.perf_counter()-inference_done}})
        except Exception as exc:send({'id':req.get('id'),'ok':False,'error':str(exc)})
    return 0
if __name__=='__main__':raise SystemExit(main())
