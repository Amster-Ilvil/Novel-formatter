"""Reference-free supplemental OCR proposal pass.

Historical OCR is optional evidence, not a decision and not an extra vote for a
recognizer already run on the same page. Page identity must match. Preserve
the primary text and each proposal's source offsets; no implicit writeback.
"""
from collections import defaultdict
from difflib import SequenceMatcher
import hashlib
import unicodedata

def norm(text):
    return ''.join(c for c in unicodedata.normalize("NFC", str(text or "")) if not c.isspace() and c not in "\u200b\ufeff\u00ad")

def _ops(base, other):
    # Keep entire contiguous edits atomic: do not manufacture individual votes.
    return [(i,j,other[k:l]) for op,i,j,k,l in SequenceMatcher(None,base,other,autojunk=False).get_opcodes() if op!="equal"]

# Only typography-class punctuation is eligible; do not treat ー, 一,
# numbers, letters, or kana as interchangeable with a dash.
_DASH = frozenset("─━―—–")
def punctuation_variant(old, new):
    """Same-length representational variants, never insertion/deletion."""
    if not old or not new or old == new or len(old) != len(new):
        return False
    for a,b in zip(old,new):
        if a == b:
            if not (unicodedata.category(a).startswith("P") or a in _DASH):return False
            continue
        if a in _DASH and b in _DASH:continue
        if (unicodedata.category(a).startswith("P") and unicodedata.category(b).startswith("P")
                and unicodedata.normalize("NFKC",a)==unicodedata.normalize("NFKC",b)):continue
        return False
    return True

def _lexical_view(text):
    kept=[(i,c) for i,c in enumerate(text)
          if not unicodedata.category(c).startswith("P") and c not in _DASH and c != "⋯"]
    return "".join(c for _,c in kept), [i for i,_ in kept]

def _lexical_ops(base, other):
    # Punctuation is ignored only for alignment. Map every substitution back
    # to exact raw offsets, never normalize the raw text or change a length.
    left,li=_lexical_view(base)
    right,ri=_lexical_view(other)
    if not left or not right:return []
    matcher=SequenceMatcher(None,left,right,autojunk=False)
    if matcher.ratio()<.85:return []
    edits=[]
    def letter(c):return (0x3041<=ord(c)<=0x30fa or 0x3400<=ord(c)<=0x9fff) and c not in "ー一二ニ"
    for op,i,j,k,l in matcher.get_opcodes():
        if op!="replace" or not 1<=j-i==l-k<=3:continue
        if li[j-1]-li[i]!=j-i-1 or ri[l-1]-ri[k]!=l-k-1:continue
        # 二/ニ can be a genuine number or a name. Only expose an
        # exact 1-character alternative in a katakana context, not a
        # numeric substitution. It remains a pending visual proposal.
        kana_pair=(j-i==l-k==1 and {left[i],right[k]}=={"二","ニ"}
                   and ((i>0 and k>0 and 0x30a1<=ord(left[i-1])<=0x30fa and left[i-1]==right[k-1])
                        or (j<len(left) and l<len(right) and 0x30a1<=ord(left[j])<=0x30fa and left[j]==right[l])))
        if not kana_pair and not all(letter(c) for c in left[i:j]+right[k:l]):continue
        # At least two adjacent matching lexical characters on one side.
        before=i>=2 and k>=2 and left[i-2:i]==right[k-2:k]
        after=j+2<=len(left) and l+2<=len(right) and left[j:j+2]==right[l:l+2]
        if before or after:edits.append((li[i],li[j-1]+1,other[ri[k]:ri[l-1]+1]))
    return edits

def _typographic_run_kind(text):
    # Only visually ambiguous length/encoding variants of the same mark.
    # Do not treat long-vowel mark, hyphen, middle dot or kanji as dashes.
    if 1 <= len(text) <= 6 and all(c in _DASH for c in text):
        return "dash"
    if 1 <= len(text) <= 6 and all(c in "…⋯" for c in text):
        return "ellipsis"
    if 3 <= len(text) <= 6 and all(c in ".．" for c in text):
        return "ellipsis"
    return None

def _whole_punctuation_gaps(base, other):
    """Match complete mark runs between two unchanged lexical neighbours.
    Only within matched lexical spans; exact raw offsets; no missing marks
    inferred and no text or numeric substitutions. Evidence, not approval.
    """
    left,li=_lexical_view(base)
    right,ri=_lexical_view(other)
    if not left or not right:return []
    matcher=SequenceMatcher(None,left,right,autojunk=False)
    if matcher.ratio()<.85:return []
    edits=[]
    for a,b,n in matcher.get_matching_blocks():
        for t in range(2,n-1):
            i,j=li[a+t-1]+1,li[a+t]
            k,l=ri[b+t-1]+1,ri[b+t]
            old,new=base[i:j],other[k:l]
            kind=_typographic_run_kind(old)
            if len(old)!=len(new) and kind and kind==_typographic_run_kind(new):
                edits.append((i,j,new))
    return edits


def _edge_punctuation_runs(base, other):
    """Bounded same-class mark runs at a column/page boundary.
    Require a six-character identical lexical anchor and unchanged surrounding
    punctuation (quotes included). The proposed span is the exact raw run.
    Never infer a missing mark, replace a long vowel, or change text.
    """
    import re
    left,li=_lexical_view(base)
    right,ri=_lexical_view(other)
    if min(len(left),len(right))<6:return []
    if SequenceMatcher(None,left,right,autojunk=False).ratio()<.85:return []
    pattern=re.compile(r"[─━―—–]+|[…⋯‥]+|[.．]{3,}")
    result=[]
    for edge in ("start","end"):
        if edge=="start":
            if left[:6]!=right[:6]:continue
            x,y=base[:li[0]],other[:ri[0]]
            offset=0
        else:
            if left[-6:]!=right[-6:]:continue
            x,y=base[li[-1]+1:],other[ri[-1]+1:]
            offset=li[-1]+1
        a,b=list(pattern.finditer(x)),list(pattern.finditer(y))
        if len(a)!=1 or len(b)!=1:continue
        a,b=a[0],b[0]
        old,new=a.group(),b.group()
        def kind(v):
            return "ellipsis" if 1<=len(v)<=6 and all(c in "…⋯‥" for c in v) else _typographic_run_kind(v)
        if old==new or not kind(old) or kind(old)!=kind(new):continue
        if x[:a.start()]!=y[:b.start()] or x[a.end():]!=y[b.end():]:continue
        result.append((offset+a.start(),offset+a.end(),new))
    return result

def _lexical_insertions(base, other):
    """Expose bounded Japanese text omissions hidden by mark variants.

    Require exact surrounding lexical anchors. At a row beginning permit
    only a punctuation-led prefix with at least six matching right chars.
    No guessed text, digits, punctuation edits, or cross-page operations.
    """
    left,li=_lexical_view(base)
    right,ri=_lexical_view(other)
    if not left or not right:return []
    matcher=SequenceMatcher(None,left,right,autojunk=False)
    # Short line with a 5-character omission can score below .85.
    if matcher.ratio()<.78:return []
    ops=matcher.get_opcodes()
    result=[]
    for idx,(op,i,j,k,l) in enumerate(ops):
        if op!="insert" or not 1<=l-k<=6 or i>=len(li):continue
        if ri[l-1]-ri[k]!=l-k-1:continue
        value=other[ri[k]:ri[l-1]+1]
        if not all((0x3041<=ord(c)<=0x30fa or 0x3400<=ord(c)<=0x9fff)
                   and c not in "一二三四五六七八九十〇零" for c in value):continue
        if idx+1>=len(ops):continue
        following=ops[idx+1]
        if following[0]!="equal" or following[2]-following[1]<4:continue
        previous=ops[idx-1] if idx else None
        interior=previous is not None and previous[0]=="equal" and previous[2]-previous[1]>=3
        prefix=(i==k==0 and li[0]>0 and ri[0]>0
                and base[0] in "「『（〈《" and other[0]==base[0]
                and following[2]-following[1]>=6)
        if l-k==1:
            # Single-glyph omissions need stronger bilateral anchors and
            # unambiguous insertion geometry. A digit/number is excluded above.
            if not (interior and previous[2]-previous[1]>=5 and following[2]-following[1]>=5):
                continue
            if i==0 or li[i]-li[i-1]!=1 or k==0 or ri[k]-ri[k-1]!=1:
                continue
        elif not (interior or prefix):continue
        # Insertion lies after existing punctuation and immediately before
        # the right-hand anchor. If punctuation occurs after inserted text
        # in the source, the raw location is ambiguous; do not propose it.
        if l>=len(ri) or ri[l]!=ri[l-1]+1:continue
        result.append((li[i],li[i],value))
    return result


def terminal_digit_punctuation_risks(base, sources):
    """A terminal numeric-looking pair after an ellipsis may be !?.
    Preserve actual digits; expose observed alternative only as visual evidence.
    No automatic edit even if several recognizers agree.
    """
    import re
    m=re.fullmatch(r"(.*?)([…‥⋯.．]{1,12})([0-9０-９]{1,2})([」』）])",base)
    if not m:return []
    prefix,mark,digits,close=m.groups()
    if len(_lexical_view(prefix)[0])<2:return []
    found=defaultdict(set)
    for family,text in sources.items():
        other=norm(text)
        a=re.fullmatch(r"(.*?)([…‥⋯.．]{1,12})([!?！？]{1,2})([」』）])",other)
        if a and a.group(1)==prefix and a.group(4)==close:
            found[a.group(3)].add(family)
    return [{"start":m.start(3),"end":m.end(3),"old":digits,"new":v,
             "families":sorted(fs),"reason":"terminal_digit_punctuation_visual_review",
             "requires_visual_review":True,"approved":False} for v,fs in sorted(found.items())]

def numeric_span_risks(base, sources):
    """Observed numeric alternatives with bounded, matching context.
    Risk only: keep printed numbers and alphanumeric codes immutable until
    a reviewer confirms the original image. No digit is inferred.
    """
    import re
    left,li=_lexical_view(base)
    if not left:return []
    votes=defaultdict(set)
    allowed=re.compile(r"[0-9０-９A-Za-zＡ-Ｚａ-ｚー一二三四五六七八九十〇零]*")
    for family,raw in sorted(sources.items()):
        other=norm(raw)
        right,ri=_lexical_view(other)
        if not right:continue
        matcher=SequenceMatcher(None,left,right,autojunk=False)
        if matcher.ratio()<.80:continue
        ops=matcher.get_opcodes()
        for n,(op,i,j,k,l) in enumerate(ops):
            if op=="equal" or max(j-i,l-k)>4:continue
            old,new=left[i:j],right[k:l]
            if not new or not any(c.isdecimal() for c in new):continue
            if not (allowed.fullmatch(old) and allowed.fullmatch(new)):continue
            if unicodedata.normalize("NFKC",old)==unicodedata.normalize("NFKC",new):continue
            prev=ops[n-1] if n else None
            nxt=ops[n+1] if n+1<len(ops) else None
            before=prev[2]-prev[1] if prev and prev[0]=="equal" else 0
            after=nxt[2]-nxt[1] if nxt and nxt[0]=="equal" else 0
            if not (before>=3 and after>=3 or i==0 and k==0 and after>=6
                    or j==len(left) and l==len(right) and before>=6
                    or before>=6 and 0<after<3 and j+after==len(left)
                    or after>=6 and 0<before<3 and i==before):
                continue
            if j>i:
                a,b=li[i],li[j-1]+1
                if base[a:b]!=old:continue
            else:
                # A numeric insertion separated from either neighbouring
                # glyph by punctuation has ambiguous raw placement.
                if i==0:a=b=li[0]
                elif i==len(li):a=b=li[-1]+1
                elif li[i]==li[i-1]+1:a=b=li[i]
                else:continue
            if other[ri[k]:ri[l-1]+1]!=new:continue
            votes[(a,b,old,new)].add(family)
    return [{"start":a,"end":b,"old":old,"new":new,"families":sorted(fs),
             "reason":"numeric_span_visual_review","requires_visual_review":True,"approved":False}
            for (a,b,old,new),fs in sorted(votes.items()) if len(fs)>=1]

def proposals(base, sources, *, page_sha256, source_sha256, min_support=3):
    """Return provisional text and audit; input family -> one independent text.

    Same-family repetitions must be resolved by the caller, not counted as votes.
    Absent or globally misaligned streams abstain. All edits remain pending.
    """
    if not page_sha256 or page_sha256 != source_sha256:
        raise ValueError("page identity mismatch")
    base=norm(base)
    votes=defaultdict(set); lexical_votes=defaultdict(set); gap_votes=defaultdict(set); insertion_votes=defaultdict(set); eligible=[]; blocked=[]
    for family,text in sorted(sources.items()):
        other=norm(text)
        for edit in _lexical_insertions(base,other):
            insertion_votes[edit].add(family)
        for edit in _whole_punctuation_gaps(base,other)+_edge_punctuation_runs(base,other):
            gap_votes[edit].add(family)
        for edit in _lexical_ops(base,other):
            lexical_votes[edit].add(family)
        if not other or SequenceMatcher(None,base,other,autojunk=False).ratio()<.85:
            blocked.append(family);continue
        eligible.append(family)
        for i,j,value in _ops(base,other):
            votes[(i,j,value)].add(family)
    raw_votes={key:set(families) for key,families in votes.items()}
    for key,families in lexical_votes.items():
        votes[key].update(families)
    for key,families in gap_votes.items():
        votes[key].update(families)
    for key,families in insertion_votes.items():
        votes[key].update(families)
    audit=[]
    for (i,j,value),families in sorted(votes.items()):
        old=base[i:j]
        # No removal of printed digits/short titles. Require a small local span,
        # and agreement of independent engines; ambiguous edits stay reviewable.
        # Two independent observations of the same typographic variant
        # can raise a review proposal, not an approval or a change to fusion.
        typographic=punctuation_variant(old,value)
        punctuation_supported=typographic and len(families)>=2
        accepted=(len(families)>=min_support and max(len(old),len(value))<=4
                  and not any(c.isdecimal() for c in old+value)
                  and (i>0 or j<len(base)))
        lexical_supported=(len(lexical_votes.get((i,j,value),set()))>=2 and bool(lexical_votes.get((i,j,value),set())-raw_votes.get((i,j,value),set())))
        gap_supported=len(gap_votes.get((i,j,value),set()))>=2
        insertion_supported=len(insertion_votes.get((i,j,value),set()))>=2
        accepted=accepted or insertion_supported or gap_supported or (punctuation_supported and len(old)<=4 and (i>0 or j<len(base))) or lexical_supported
        audit.append(dict(start=i,end=j,old=old,new=value,families=sorted(families),
                          suggested=accepted,state="pending",reason=("anchored_lexical_omission_review" if insertion_supported else "whole_punctuation_run_review" if gap_supported else "typography_variant_review" if punctuation_supported else "punctuation_neutral_local_review" if lexical_supported else "independent_local_support") if accepted else "insufficient_or_sensitive"))
    # A fragmented edit inside a supported complete run is redundant, not
    # an independent edit. Preserve its audit and suppress only punctuation
    # fragments whose sources are already covered by that complete candidate.
    whole=[r for r in audit if r["suggested"] and r["reason"]=="whole_punctuation_run_review"]
    for q in audit:
        if q in whole:continue
        for z in whole:
            if (z["start"]<=q["start"]<=q["end"]<=z["end"]
                    and set(q["families"])<=set(z["families"])
                    and all(unicodedata.category(c).startswith("P") or c in _DASH or c=="⋯" for c in q["old"]+q["new"])):
                q["suggested"]=False;q["reason"]="represented_by_whole_punctuation_run"
                break
    candidates=[r for r in audit if r["suggested"]]
    for q in candidates:
        # Insertion at an edit boundary is also ambiguous: no competing write.
        if any(q is not z and q["start"]<=z["end"] and z["start"]<=q["end"] for z in candidates):
            q["suggested"]=False;q["reason"]="overlapping_proposals"
    result=base
    for q in reversed(audit):
        if q["suggested"]:
            result=result[:q["start"]]+q["new"]+result[q["end"]:]
    return result, {"base_sha256":hashlib.sha256(base.encode()).hexdigest(),
                    "page_sha256":page_sha256,"eligible_families":eligible,
                    "abstaining_families":blocked,"edits":audit,
                    "visual_only":terminal_digit_punctuation_risks(base,sources)+numeric_span_risks(base,sources),
                    "full_page_review_required":True,"approved":False}
