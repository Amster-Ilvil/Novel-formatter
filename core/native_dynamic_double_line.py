"""Review-only dynamic double-line candidates from independent page OCR geometry.
No text writeback. Preserve baseline and never sample outside the accepted slot.
"""
import hashlib
from pathlib import Path
from PIL import Image, ImageDraw
from .native_narrow_recrop_review import proposals
from .native_column_ownership_review import inspect_ownership, split_long_column
from .native_column_extent_review import extent_candidate
from .model_native_column_input import native_column_canvas, HAYAI_NATIVE, MANGA_NATIVE


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_candidates(image, columns, blocks, baseline_paths, out_dir):
    """Source image is the exact page/ROI submitted to independent NDL detection.
    baseline_paths maps zero-based physical column indices to original PNGs.
    Raw and guard-erased variants are evidence, not replacement geometry.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for candidate in proposals(columns, blocks, image_size=image.size):
        i = candidate['column'] - 1
        if i not in baseline_paths:
            continue
        left, top, right, bottom = candidate['crop_box']
        folder = out / f'c{i+1:03d}'
        folder.mkdir()
        files = {}
        def save(name, img):
            p = folder / (name+'.png')
            img.save(p)
            files[name] = {'path':str(p),'sha256':sha(p),'size':list(img.size)}
        with Image.open(baseline_paths[i]) as old:
            save('baseline',old)
        with image.crop((left,top,right,bottom)).convert('RGB') as raw:
            save('expanded_raw',raw)
            guarded = raw.copy()
            draw = ImageDraw.Draw(guarded)
            for x,y,r,b in candidate['own_guard_overlap_boxes']:
                x,y,r,b = max(left,int(x)),max(top,int(y)),min(right,int(r)),min(bottom,int(b))
                if x<r and y<b:
                    draw.rectangle((x-left,y-top,r-left-1,b-top-1),fill='white')
            # Old own-column Ruby boxes can be wrong precisely when a narrow
            # detector truncated the body. Never blank pixels inside the NDL core.
            # The aggressive variant above is diagnostic-only, not a safe input.
            save('expanded_guarded',guarded)
            # A conflicting guard is not reliable Ruby evidence. A detector
            # box is also not a pixel-precise stroke mask: restoring just its
            # interior can still erase strokes in the halo. Defer ALL old
            # erasure for this recovery candidate, including boundary pixels.
            # Preserve the entire raw crop; Ruby ownership stays unresolved.
            protected = raw.copy()
            save('expanded_core_protected',protected)
            for name,img in [('raw',raw),('guarded',guarded),('core_protected',protected)]:
                for engine,profile in [('hayai',HAYAI_NATIVE),('48px',MANGA_NATIVE)]:
                    with native_column_canvas(img,profile) as canvas:
                        save(f'{engine}_{name}',canvas)
            candidate['ownership_audit'] = inspect_ownership(raw, candidate['crop_box'], candidate['ndl_box'], candidate['own_guard_overlap_boxes'])
            old_l,old_t,old_r,old_b = candidate['original_box']
            candidate['boundary_audit'] = {'original_top_outside_px':max(0,top-old_t), 'original_bottom_outside_px':max(0,old_b-bottom), 'original_left_outside_px':max(0,left-old_l), 'original_right_outside_px':max(0,old_r-right), 'review_only':True}
            candidate['boundary_audit']['requires_extent_review'] = any(candidate['boundary_audit'][k]>0 for k in ('original_top_outside_px','original_bottom_outside_px','original_left_outside_px','original_right_outside_px'))
            segments = []
            for index, box in enumerate(split_long_column(raw), 1):
                with raw.crop(box) as chunk:
                    save(f'segment_{index:02d}', chunk)
                    for engine, profile in [('hayai',HAYAI_NATIVE),('48px',MANGA_NATIVE)]:
                        with native_column_canvas(chunk,profile) as canvas:
                            save(f'{engine}_segment_{index:02d}',canvas)
                segments.append({'index':index,'local_box':list(box),'source_box':[left+box[0],top+box[1],left+box[2],top+box[3]],'review_only':True})
            candidate['segments'] = segments
            candidate['segment_policy'] = 'partition_without_row_loss_no_automatic_join'
            extent = extent_candidate(image, columns, candidate)
            candidate['extent_review'] = extent
            if extent['status'] == 'ink_extension_review':
                with image.crop(tuple(extent['box'])).convert('RGB') as extended:
                    save('extent_union_raw', extended)
                    for engine, profile in [('hayai', HAYAI_NATIVE), ('48px', MANGA_NATIVE)]:
                        with native_column_canvas(extended, profile) as canvas:
                            save(f'{engine}_extent_union', canvas)
            guarded.close()
            protected.close()
        candidate.update(files=files, review_only=True,auto_propagate=False,
                         requires_ruby_review=bool(candidate['own_guard_overlap_count']),
                         ruby_guard_policy='defer_all_old_guard_erasure',
                         ruby_ownership_status=('unresolved' if candidate['own_guard_overlap_count'] else 'no_old_guard_conflict'),
                         preferred_review_variants=['hayai_core_protected','48px_core_protected'],
                         diagnostic_only_variants=['expanded_guarded','hayai_guarded','48px_guarded'],
                         review_variants=['expanded_raw','expanded_core_protected','hayai_raw','48px_raw','hayai_core_protected','48px_core_protected'])
        records.append(candidate)
    return records


def compare_variants(baseline, candidate):
    """Same recognizer A/B is never an independent vote; preserve disagreements."""
    if not isinstance(baseline,str) or not isinstance(candidate,str) or not baseline.strip() or not candidate.strip():
        return 'pending_missing'
    if any(ch in baseline+candidate for ch in '□�'):
        return 'pending_rejection'
    if baseline == candidate:
        return 'stable_same_engine'
    return 'pending_disagreement'
