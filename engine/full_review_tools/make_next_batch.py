"""Create a pending-page package, using only the immutable review workspace and ledger."""
import argparse,json,zipfile
from pathlib import Path
if __package__:
 from .review_ledger import load_workspace,load_ledger,validate_snapshot
 from .review_roundtrip import check_page,sha,stable_sha
 from .evidence_triage import classify
else:
 from review_ledger import load_workspace,load_ledger,validate_snapshot
 from review_roundtrip import check_page,sha,stable_sha
 from evidence_triage import classify

def make(root,ledger,out,count=10,*,priority=False):
 if not 1<=count<=50:raise ValueError("count must be 1–50")
 root,idx,digest=load_workspace(root);history,latest=load_ledger(ledger,root,idx,digest);out=Path(out)
 if out.exists():raise ValueError('output already exists')
 pages=[];prior=[]
 candidates=list(idx.values())
 if priority:
  def rank(p):
   t=classify(p)
   return (-int(bool((p.get("fusion_binding") or {}).get("groups"))), -int(bool(t["suspect_row_ids"])), -int(t["route"]=="full_page_layout_review"),-int(bool(p.get("missing_source_slots"))),-len(t["unassigned_ids"]),-len((p.get("findtext_crop_advice") or {}).get("risk_rows",[])),-len(t["missing_geometry_row_ids"]),-len(t["disagreement_row_ids"]))
  candidates.sort(key=rank)
 for p in candidates:
  d=latest.get(p['page'])
  if d and validate_snapshot(p,d)['review_complete']:continue
  check_page(root,p);pages.append(p)
  if d:prior.append({'page':p['page'],'previous_decision_sha256':stable_sha(d),'snapshot':d})
  if len(pages)>=count:break
 if not pages:raise ValueError('no pending pages')
 with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  z.writestr('pages.jsonl',''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in pages));z.writestr('prior_partial_decisions.jsonl',''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in prior))
  z.writestr('batch_manifest.json',json.dumps({'schema':'nf_review_batch_v2','workspace_manifest_sha256':digest,'pages':[p['page'] for p in pages],'existing_partial_pages':[x['page'] for x in prior],'electronic_reference_included':False,'selection':'risk_priority' if priority else 'page_order'},ensure_ascii=False,indent=2))
  z.writestr('revision_authorizations_template.json',json.dumps({p['page']:p['previous_decision_sha256'] for p in prior},ensure_ascii=False,indent=2))
  manual=[u['manual_heading']['crop'] for p in pages for u in p['unassigned'] if 'manual_heading' in u]
  z.write(Path(__file__).with_name('GPT_PROMPT.txt') if __package__ and not manual else root/'GPT_PROMPT.txt','GPT_PROMPT.txt')
  if not __package__ and manual:
   import re
   for name in sorted(set(manual)):
    if not re.fullmatch(r'ai_review/glyphs/[0-9a-f]{32}\.png',name):raise ValueError('invalid heading crop')
    path=(root/name).resolve()
    if not path.is_relative_to(root.resolve()):raise ValueError('invalid heading path')
    z.write(path,name)
  if __package__:
   from .compact_ai import compact_page
   from .publication_ai import build_view
   _,side=build_view(root,pages,[compact_page(p,latest.get(p['page']),digest) for p in pages],all_pages=idx.values(),mode='full')
   for name,data in side.items():z.writestr(name,data)
  z.writestr('evidence_triage.jsonl',''.join(json.dumps(classify(p),ensure_ascii=False)+'\n' for p in pages))
  for p in pages:z.write(root/p['image'],p['image'])
 return [p['page'] for p in pages]
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('workspace');a.add_argument('ledger');a.add_argument('output');a.add_argument('--count',type=int,default=10);a.add_argument('--priority',action='store_true');v=a.parse_args()
 if not 1<=v.count<=50:raise ValueError('count must be 1–50')
 print(json.dumps(make(v.workspace,v.ledger,v.output,v.count,priority=v.priority),ensure_ascii=False))
