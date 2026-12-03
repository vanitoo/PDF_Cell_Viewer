"""Automatic geometry tuning through PDF Cell Viewer API. Python stdlib only."""
import argparse, json, pathlib, random, urllib.request, urllib.error, uuid, sys, time
from terminal_progress import Progress
DEFAULT=dict(gap=13,length=35,sensitivity=9,min_width=12,min_height=7,fill=65,filter=True,deskew=True,stamps=True,debug=False,mode='auto',method='both',anchors=True,align=False,align_rotate=True,align_scale=True,align_translate=True)
SPACE={'gap':[3,7,10,13,18,24,32,45], 'length':[20,28,35,45,55,70,90], 'sensitivity':[3,5,7,9,12,16,20], 'min_width':[5,8,12,18,25], 'min_height':[4,7,10,14,20], 'fill':[45,55,65,75,85], 'method':['both','components','intersections'], 'filter':[True,False], 'deskew':[True,False], 'stamps':[True,False]}
def run():
    p=argparse.ArgumentParser(description='PDF Cell Viewer: automatic geometry tuning and template generation')
    p.add_argument('pdf',type=pathlib.Path);p.add_argument('--url',default='http://127.0.0.1:8765');p.add_argument('--trials',type=int,default=50);p.add_argument('--pages',default='1',help='1-based pages, e.g. 1,2,5');p.add_argument('--reference-page',type=int);p.add_argument('--name');p.add_argument('--output',type=pathlib.Path,default=pathlib.Path('autotune_results'));p.add_argument('--seed',type=int,default=42);p.add_argument('--no-save',action='store_true');p.add_argument('--mode',choices=['auto','scan','vector'],default='auto');p.add_argument('--timeout',type=int,default=120)
    a=p.parse_args(); rng=random.Random(a.seed); base=a.url.rstrip('/')
    if not 1<=a.trials<=5000:p.error('--trials must be 1..5000')
    pages=list(dict.fromkeys(int(i) for i in a.pages.split(',')));ref=a.reference_page or pages[0]
    if ref not in pages:p.error('--reference-page must be in --pages')
    def call(path,payload=None,raw=False):
        data=payload if raw else (json.dumps(payload).encode() if payload is not None else None)
        req=urllib.request.Request(base+path,data=data,headers={'Content-Type':'application/pdf' if raw else 'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=a.timeout) as r: result=json.load(r)
        except urllib.error.HTTPError as e:raise RuntimeError(f'{path}: HTTP {e.code}: {e.read().decode(errors="replace")[:500]}') from e
        if isinstance(result,dict) and 'error' in result:raise RuntimeError(result['error'])
        return result
    health=call('/api/v1/health');print('Server:',health,flush=True)
    if health.get('version') not in ('0.3.2','0.3.3'):print('Warning: expected server v0.3.2 or v0.3.3',flush=True)
    print('Uploading',a.pdf.name,flush=True)
    doc=call('/parse',a.pdf.read_bytes(),True);token=doc['id']
    if any(not 1<=i<=doc['count'] for i in pages):p.error('Page outside PDF')
    a.output.mkdir(parents=True,exist_ok=True)
    prefix=a.output/('run-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]);prefix.mkdir()
    def write(name,obj):
        tmp=prefix/(name+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(prefix/name)
    def evaluate(opts,page,detail=False):return call('/api/v1/tune',dict(id=token,page=page-1,settings=opts,details=detail))
    history=[];seen=set();baseline={**DEFAULT,'mode':a.mode}
    progress=Progress('TRAIN',a.trials*len(pages))
    for i in range(a.trials):
        if i==0: opts=baseline.copy()
        else:
            for attempt in range(100):
                if i%3==0 or len(history)<3:opts={**baseline,**{k:rng.choice(v) for k,v in SPACE.items()}}
                else:
                    parent=rng.choice(sorted(history,key=lambda r:-r['score'])[:min(5,len(history))]);opts=parent['settings'].copy()
                    for k in rng.sample(list(SPACE),rng.randint(1,4)):opts[k]=rng.choice(SPACE[k])
                if json.dumps(opts,sort_keys=True) not in seen:break
            else:break
        seen.add(json.dumps(opts,sort_keys=True));results=[]
        for j,page in enumerate(pages,1):
            task=f'iter {i+1}/{a.trials} {a.pdf.name}:{page} ({j}/{len(pages)})'
            progress.begin(task)
            r=evaluate(opts,page);results.append({'page':page,'mode':r['mode'],**r['metrics']})
            progress.advance(task)
        scores=[r['score'] for r in results];score=.75*sum(scores)/len(scores)+.25*min(scores)
        entry=dict(trial=i+1,score=round(score,6),settings=opts,pages=results);history.append(entry)
        ranked=sorted(history,key=lambda r:-r['score']);best=ranked[0]
        write('report.json',dict(pdf=a.pdf.name,pages=pages,seed=a.seed,completed=len(history),baseline=history[0],best=best,top=ranked[:10],trials=history))
        write('best-settings.json',dict(version=1,settings=best['settings'],ocr=False))
        progress.log(f"[{i+1}/{a.trials}] score={score:.3f} best={best['score']:.3f} cells={[r['cells'] for r in results]}")
        if i==0 and all(r['mode']=='PDF' for r in results):
            print('Vector pages: scan parameters do not affect these pages; stopping search.',flush=True);break
    progress.finish(f'Training complete: {len(history)} combinations')
    print(f'Building template from page {ref}...',flush=True)
    best=max(history,key=lambda r:r['score']);r=evaluate(best['settings'],ref,True)
    if not r['cells'] or best['score']<=0:raise RuntimeError('No usable geometry; report and settings saved, template not created')
    fields=[];w,h=r['width'],r['height']
    for c in r['cells']:
        box=[max(0.,min(1.,v/s)) for v,s in zip(c['box'],[w,h,w,h])]
        if box[0]>=box[2] or box[1]>=box[3]:continue
        n=len(fields)+1;fields.append(dict(key=f'cell_{n:03d}',number=str(n),name=f'Ячейка {n}',box=box))
    if not 1<=len(fields)<=500:raise RuntimeError('Expected 1..500 valid cells; settings/report saved')
    t=dict(version=1,id='auto-'+uuid.uuid4().hex[:16],name=(a.name or 'Auto: '+a.pdf.stem)[:150],settings={**best['settings'],'align':False},ocr=False,fields=fields)
    if len(r.get('reference',{}).get('lines',[]))>=8:t['reference']=r['reference']
    write('template.json',t)
    if not a.no_save:call('/api/v1/templates',t)
    print(f"Baseline {history[0]['score']:.3f}; best {best['score']:.3f}; template {len(fields)} fields; ID {t['id']}\nResults: {prefix.resolve()}\nReview geometry and rename semantic fields in the portal.",flush=True)
if __name__=='__main__':
    try:
        if any(x=='--input-dir' or x.startswith('--input-dir=') for x in sys.argv[1:]):
            from autotune_multi import run as multi_run
            multi_run()
        else:run()
    except KeyboardInterrupt:
        print('\nInterrupted (KeyboardInterrupt / Ctrl+C signal). Completed iterations are saved in report.json. Multi-document runs can be continued with --resume.',file=sys.stderr,flush=True)
        sys.exit(130)
    except Exception as e:
        print(f'\nFailed: {type(e).__name__}: {e}',file=sys.stderr,flush=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)
