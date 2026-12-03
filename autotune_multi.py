"""Multi-document AutoTune. Training and validation are disjoint; OCR is off."""
import argparse
import collections
import hashlib
import json
import pathlib
import random
import statistics
import time
import urllib.error
import urllib.request
import uuid

import cv2
import numpy as np
import alignment as align
from autotune import DEFAULT, SPACE
from terminal_progress import Progress

cv2.setNumThreads(1)


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def evenly(items, count):
    if count >= len(items):
        return list(items)
    if count <= 0:
        return []
    if count == 1:
        return [items[len(items)//2]]
    return [items[round(i*(len(items)-1)/(count-1))] for i in range(count)]


def split_pages(count, train, validation):
    all_pages = list(range(1, count+1))
    # Reserve at least one holdout for every multi-page document.
    train_pages = evenly(all_pages, min(train, max(1, count-1)))
    remaining = [i for i in all_pages if i not in train_pages]
    return train_pages, remaining if validation == 'all' else evenly(remaining, int(validation))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


class API:
    def __init__(self, base, timeout):
        self.base, self.timeout = base.rstrip('/'), timeout
        self.tokens = collections.OrderedDict()

    def call(self, endpoint, payload=None, raw=False):
        data = payload if raw else (json.dumps(payload).encode() if payload is not None else None)
        req = urllib.request.Request(self.base+endpoint, data=data, headers={'Content-Type':'application/pdf' if raw else 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                result = json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError(endpoint+': HTTP '+str(e.code)+': '+e.read().decode(errors='replace')[:800]) from e
        if isinstance(result, dict) and 'error' in result:
            raise RuntimeError(result['error'])
        return result

    def upload(self, path):
        if path not in self.tokens:
            self.tokens[path] = self.call('/parse', path.read_bytes(), True)
            while len(self.tokens)>4:
                self.tokens.popitem(last=False)
        self.tokens.move_to_end(path)
        return self.tokens[path]

    def page(self, path, page, opts, details=False, template=None):
        for attempt in range(2):
            token = self.upload(path)['id']
            payload = dict(id=token, page=page-1, settings=opts, details=details)
            if template is not None:
                payload['template'] = template
            try:
                return self.call('/api/v1/tune', payload)
            except RuntimeError as e:
                # The existing server retains only four PDFs; recover an evicted token.
                if attempt or token not in str(e):
                    raise
                self.tokens.pop(path, None)


def aggregate(rows):
    if not rows:
        return None
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r['file']].append(r['score'])
    by_file = {k:dict(pages=len(v), mean=round(statistics.mean(v),6), worst=min(v)) for k,v in groups.items()}
    avg = statistics.mean(v['mean'] for v in by_file.values())
    worst = min(r['score'] for r in rows)
    return dict(score=round(.75*avg+.25*worst,6), mean=round(avg,6), worst=worst, files=by_file)


def intersection(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def iou(a,b):
    ov=intersection(a,b)
    return ov/max(area(a)+area(b)-ov,1e-12)


def median_box(boxes):
    return [statistics.median(v) for v in zip(*boxes)]


def normalize_cells(result, M):
    """M maps reference to page; invert it to vote in reference coordinates."""
    inverse = cv2.invertAffineTransform(np.asarray(M,dtype=np.float64))
    boxes = []
    for c in result['cells']:
        x,y,a,b = c['box']
        p = np.asarray(c.get('polygon',[[x,y],[a,y],[a,b],[x,b]]),dtype=np.float64)
        p = p/[result['width'],result['height']]*[align.W,align.H]
        p = (p@inverse[:,:2].T+inverse[:,2])/[align.W,align.H]
        box = [*p.min(axis=0),*p.max(axis=0)]
        if min(box)<-.015 or max(box)>1.015:
            continue
        box = [float(max(0,min(1,v))) for v in box]
        if area(box)>0:
            boxes.append(box)
    return boxes


def registration(ref, target):
    if ref is target:
        return np.eye(2,3).tolist(), dict(applied=False, score_before=1., score_after=1., accepted=True, reason='reference')
    M, info = align.register(ref['result']['reference']['lines'],target['result']['reference']['lines'])
    info['accepted'] = bool(info['applied'] or info.get('score_before',0)>=.75)
    return M.tolist(), info


def choose_reference(details, requested):
    usable = [d for d in details if len(d['result'].get('reference',{}).get('lines',[]))>=8 and d['result']['cells']]
    if not usable:
        raise RuntimeError('No training page has sufficient reference lines and cells')
    if requested != 'auto':
        file, page = requested.rsplit(':',1)
        candidates = [d for d in usable if d['file']==file and d['page']==int(page)]
        if not candidates:
            raise ValueError('Reference must be a usable training page: filename.pdf:page')
    else:
        # One strong candidate per file; cap the reference search to six.
        ranked = sorted(usable,key=lambda d:-d['result']['metrics']['score'])
        candidates = list({d['file']:next(x for x in ranked if x['file']==d['file']) for d in ranked}.values())[:6]
    records=[]
    best=None
    progress=Progress('REFERENCE',len(candidates)*len(details))
    for ref in candidates:
        regs=[]
        for d in details:
            task=f"{ref['file']}:{ref['page']} -> {d['file']}:{d['page']}"
            progress.begin(task)
            M, info = registration(ref,d)
            progress.advance(task)
            regs.append({**info,'file':d['file'],'page':d['page'],'matrix':M})
        accepted = sum(r['accepted'] for r in regs)
        quality = statistics.mean(r['score_after'] if r['accepted'] else 0 for r in regs)
        rank = (accepted,quality,ref['result']['metrics']['score'])
        records.append(dict(file=ref['file'],page=ref['page'],accepted=accepted,mean_quality=quality))
        if best is None or rank>best[0]:
            best=(rank,ref,regs)
        progress.log(f"Reference {ref['file']}:{ref['page']} accepted {accepted}/{len(details)}")
    progress.finish()
    return best[1],best[2],records


def consensus(details, regs, threshold, min_iou, reference, progress=None):
    """One vote per training page per cluster; rejected pages count as missing."""
    total=len(details)
    totals=collections.Counter(d['file'] for d in details)
    clusters=[]
    order=sorted(range(total),key=lambda i:(details[i] is not reference,-details[i]['result']['metrics']['score']))
    for i in order:
        d=details[i]
        task=f"{d['file']}:{d['page']}"
        if progress is not None: progress.begin(task)
        if not regs[i]['accepted']:
            if progress is not None: progress.advance(task+' skipped')
            continue
        boxes=normalize_cells(d['result'],regs[i]['matrix'])
        pairs=[]
        for j,c in enumerate(clusters):
            center=c['box']
            for k,b in enumerate(boxes):
                score=iou(center,b)
                if score>=min_iou:
                    pairs.append((score,j,k))
        used_clusters,used_boxes=set(),set()
        for _,j,k in sorted(pairs,reverse=True):
            if j in used_clusters or k in used_boxes:
                continue
            c=clusters[j]
            c['votes'][i]=boxes[k]
            c['box']=median_box(c['votes'].values())
            used_clusters.add(j)
            used_boxes.add(k)
        for k,b in enumerate(boxes):
            if k not in used_boxes:
                clusters.append(dict(box=b,votes={i:b}))
        if progress is not None: progress.advance(task)
    ranked=[]
    for c in clusters:
        votes=c['votes']
        by_file=collections.Counter(details[i]['file'] for i in votes)
        fraction=len(votes)/total
        balanced=statistics.mean(by_file[f]/n for f,n in totals.items())
        ranked.append(dict(box=c['box'],votes=len(votes),support=fraction,balanced_support=balanced,
                           files={f:dict(votes=by_file[f],pages=n) for f,n in totals.items()},
                           dispersion=[statistics.median(abs(b[j]-c['box'][j]) for b in votes.values()) for j in range(4)],
                           status='candidate' if min(fraction,balanced)>=threshold else 'low_support'))
    kept=[]
    for c in sorted(ranked,key=lambda x:(-x['balanced_support'],-x['support'],sum(x['dispersion']),area(x['box']))):
        if c['status']!='candidate':
            continue
        # Reject overlapping alternative partitions. Shared edges are permitted.
        if any(intersection(c['box'],k['box'])/max(min(area(c['box']),area(k['box'])),1e-12)>.25 for k in kept):
            c['status']='overlap_review'
            continue
        c['status']='accepted'
        kept.append(c)
    kept.sort(key=lambda c:(round(c['box'][1],3),c['box'][0]))
    fields=[]
    for n,c in enumerate(kept,1):
        key=f'cell_{n:03d}'
        c['key']=key
        fields.append(dict(key=key,number=str(n),name=f'Ячейка {n}',box=c['box']))
    return fields,ranked


def run():
    p=argparse.ArgumentParser(description='Multi-document AutoTune v0.3.3')
    p.add_argument('--input-dir',type=pathlib.Path,required=True)
    p.add_argument('--pages-per-file',type=int,default=5)
    p.add_argument('--validation',default='all',help='all or number of held-out pages per file')
    p.add_argument('--trials',type=int,default=100)
    p.add_argument('--consensus',type=float,default=.8)
    p.add_argument('--match-iou',type=float,default=.55)
    p.add_argument('--reference',default='auto',help='auto or filename.pdf:page')
    p.add_argument('--resume',type=pathlib.Path,help='existing run directory')
    p.add_argument('--output',type=pathlib.Path,default=pathlib.Path('autotune_results'))
    p.add_argument('--name',default='СМГС - MultiDoc')
    p.add_argument('--url',default='http://127.0.0.1:8765')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--timeout',type=int,default=180)
    p.add_argument('--no-save',action='store_true')
    p.add_argument('--mode',choices=['auto','scan','vector'],default='auto')
    p.add_argument('--warm-start',type=pathlib.Path,help='previous AutoTune results directory')
    a=p.parse_args()
    if not 1<=a.trials<=5000 or a.pages_per_file<1 or not 0<a.consensus<=1 or not 0<a.match_iou<=1:
        p.error('Check trials, pages-per-file, consensus and match-iou')
    if a.validation!='all' and (not a.validation.isdigit() or int(a.validation)<1):
        p.error('--validation must be all or a positive integer')
    files=sorted(f.resolve() for f in a.input_dir.iterdir() if f.is_file() and f.suffix.lower()=='.pdf')
    if not files:
        p.error('No PDF files found')
    if not a.name.strip():
        p.error('--name must not be empty')
    api=API(a.url,a.timeout)
    health=api.call('/api/v1/health')
    if health.get('version')!='0.3.3':
        raise RuntimeError('Start server v0.3.3 before multi-document training')
    manifest=[]
    loading=Progress('LOAD',len(files))
    for index,f in enumerate(files,1):
        loading.begin(f'{index}/{len(files)} {f.name}')
        count=api.upload(f)['count']
        train,val=split_pages(count,a.pages_per_file,a.validation)
        manifest.append(dict(file=f.name,sha256=digest(f),count=count,train=train,validation=val))
        loading.advance(f'{f.name}: {count} pages')
        loading.log(f'PDF {index}/{len(files)}: {f.name} | pages={count} | train={train} | holdout={len(val)}')
    loading.finish()
    paths={f.name:f for f in files}
    training=[(m['file'],i) for m in manifest for i in m['train']]
    validation=[(m['file'],i) for m in manifest for i in m['validation']]
    baseline={**DEFAULT,'mode':a.mode}
    warm=[]
    if a.warm_start:
        for path in sorted(a.warm_start.rglob('best-settings.json')):
            if path.parent.name.startswith('multi-'):
                continue
            try:
                obj=json.loads(path.read_text(encoding='utf-8-sig'))
                raw=obj.get('settings',{})
                if not raw:
                    continue
                opts={**baseline,**{k:raw[k] for k in SPACE if k in raw}}
                if opts!=baseline and opts not in warm:
                    warm.append(opts)
            except (ValueError,OSError) as exc:
                print('Skip warm-start',path,exc,flush=True)
    config=dict(manifest=manifest,seed=a.seed,mode=a.mode,consensus=a.consensus,match_iou=a.match_iou,
                reference=a.reference,warm=warm,name=a.name,validation=a.validation)
    if a.resume:
        prefix=a.resume.resolve()
        checkpoint=json.loads((prefix/'report.json').read_text(encoding='utf-8'))
        if checkpoint['config']!=config:
            raise ValueError('Resume configuration or input files changed')
        history=checkpoint['trials']
        run_id=checkpoint['run_id']
        if a.trials<len(history):
            p.error('--trials is the total target, not additional trials')
    else:
        run_id=uuid.uuid4().hex[:16]
        prefix=(a.output/('multi-'+time.strftime('%Y%m%d-%H%M%S')+'-'+run_id[:6])).resolve()
        prefix.mkdir(parents=True)
        history=[]
    print('Output:',prefix,flush=True)
    print('Documents:',len(files),'Train:',len(training),'Holdout:',len(validation),'Max training requests:',a.trials*len(training),flush=True)
    if a.resume:
        print(f'Resuming after {len(history)} completed iterations; next iteration {len(history)+1}/{a.trials}',flush=True)
    file_numbers={f.name:i for i,f in enumerate(files,1)}
    def write(name,obj):
        atomic(prefix/name,obj)
    def evaluate(opts, subset, detail=False, template=None, progress=None, label=''):
        rows=[]
        previous=None
        for j,(file,page) in enumerate(subset,1):
            number=file_numbers[file]
            if progress is not None and file!=previous and len(subset)>1:
                progress.log(f'{progress.label} {label} | PDF {number}/{len(files)}: {file}'.replace('  ',' '))
            previous=file
            task=f'{label} PDF {number}/{len(files)} p{page} ({j}/{len(subset)}) {file}'.strip()
            if progress is not None: progress.begin(task)
            try:
                r=api.page(paths[file],page,opts,detail,template)
            except Exception as exc:
                if progress is not None: progress.finish()
                raise RuntimeError(f'{label} | PDF {number}/{len(files)} {file}, page {page}: {exc}') from exc
            if progress is not None: progress.advance(task)
            row=dict(file=file,page=page,mode=r['mode'],**r['metrics'])
            if 'alignment' in r:
                row['alignment']=r['alignment']
            rows.append(dict(file=file,page=page,result=r) if detail else row)
        return rows
    seen={json.dumps(r['settings'],sort_keys=True) for r in history}
    def report(stage,**extra):
        ranked=sorted(history,key=lambda r:-r['score'])
        write('report.json',dict(version=1,stage=stage,run_id=run_id,config=config,completed=len(history),baseline=history[0] if history else None,best=ranked[0] if ranked else None,top=ranked[:10],trials=history,**extra))
    training_progress=Progress('TRAIN',a.trials*len(training),len(history)*len(training))
    for i in range(len(history),a.trials):
        rng=random.Random(a.seed+i*1000003)
        if i==0:
            opts=baseline.copy()
        elif i<=len(warm):
            opts=warm[i-1].copy()
        else:
            for _ in range(100):
                if i%3==0 or len(history)<3:
                    opts={**baseline,**{k:rng.choice(v) for k,v in SPACE.items()}}
                else:
                    opts=rng.choice(sorted(history,key=lambda r:-r['score'])[:5])['settings'].copy()
                    for k in rng.sample(list(SPACE),rng.randint(1,4)):
                        opts[k]=rng.choice(SPACE[k])
                if json.dumps(opts,sort_keys=True) not in seen:
                    break
            else:
                break
        seen.add(json.dumps(opts,sort_keys=True))
        rows=evaluate(opts,training,progress=training_progress,label=f'iter {i+1}/{a.trials}')
        entry=dict(trial=i+1,settings=opts,pages=rows,**aggregate(rows))
        history.append(entry)
        best=max(history,key=lambda r:r['score'])
        report('training')
        write('best-settings.json',dict(version=1,settings=best['settings'],ocr=False))
        training_progress.log(f"[{i+1}/{a.trials}] score={entry['score']:.4f} best={best['score']:.4f} worst={entry['worst']:.4f}")
        if i==0 and all(r['mode']=='PDF' for r in rows):
            print('Vector-only sample; scan search stopped.',flush=True)
            break
    training_progress.finish(f'Training complete: {len(history)} combinations')
    best=max(history,key=lambda r:r['score'])
    report('consensus')
    detail_progress=Progress('DETAIL',len(training))
    details=evaluate(best['settings'],training,True,progress=detail_progress)
    detail_progress.finish()
    ref,regs,ref_candidates=choose_reference(details,a.reference)
    vote_progress=Progress('CONSENSUS',len(details))
    fields,votes=consensus(details,regs,a.consensus,a.match_iou,ref,vote_progress)
    vote_progress.finish(f'Consensus: {len(fields)} fields')
    ref_info=dict(file=ref['file'],page=ref['page'],candidates=ref_candidates,registrations=regs)
    write('consensus.json',dict(training_pages=len(training),threshold=a.consensus,reference=ref_info,accepted=len(fields),clusters=votes))
    if not 1<=len(fields)<=500:
        report('needs_review',reference=ref_info,fields=len(fields))
        raise RuntimeError('Consensus produced no usable template or more than 500 fields. Inspect consensus.json; adjust training/consensus.')
    template=dict(version=1,id='multi-'+run_id,name=a.name[:150],settings={**best['settings'],'anchors':True,'align':True,'align_rotate':True,'align_scale':True,'align_translate':True},
                  ocr=False,fields=fields,reference=ref['result']['reference'])
    write('template.json',template)
    print(f'Template candidate written: {prefix / "template.json"}',flush=True)
    report('validation',reference=ref_info,fields=len(fields))
    # Do not choose or modify the trained template based on the holdout results.
    baseline_rows=[]; profile_rows=[]; template_rows=[]
    validation_progress=Progress('VALIDATE',3*len(validation))
    for i,(file,page) in enumerate(validation,1):
        subset=[(file,page)]
        baseline_rows.extend(evaluate(baseline,subset,progress=validation_progress,label=f'page {i}/{len(validation)} baseline'))
        profile_rows.extend(evaluate(best['settings'],subset,progress=validation_progress,label=f'page {i}/{len(validation)} profile'))
        template_rows.extend(evaluate(best['settings'],subset,template=template,progress=validation_progress,label=f'page {i}/{len(validation)} template'))
        write('validation.json',dict(complete=False,pages=len(template_rows),total=len(validation),baseline=baseline_rows,profile=profile_rows,template=template_rows))
    validation_progress.finish(f'Validation complete: {len(template_rows)} pages')
    summary=dict(baseline=aggregate(baseline_rows),profile=aggregate(profile_rows),template=aggregate(template_rows),
                 needs_review=sum(r.get('alignment',{}).get('status')=='needs_review' for r in template_rows),
                 pages=len(validation))
    write('validation.json',dict(complete=True,summary=summary,baseline=baseline_rows,profile=profile_rows,template=template_rows))
    # Save candidates only after evaluation, not during the parameter search.
    if not a.no_save:
        print('Saving template to server...',flush=True)
        api.call('/api/v1/templates',template)
    report('complete',reference=ref_info,fields=len(fields),validation=summary,saved_to_server=not a.no_save)
    print('Fields:',len(fields),'Validation:',summary,'\nTemplate:',template['id'],'\nResults:',prefix,flush=True)
    print('Geometry scores are heuristic, not verified field accuracy. Review template and rename fields.',flush=True)
