import json, pathlib, re, threading, uuid, math
ROOT=pathlib.Path(__file__).parent
LOCK=threading.RLock()
KEY=re.compile(r'^[A-Za-z0-9_-]{1,80}$')
def validate(t):
    if not isinstance(t,dict) or t.get('version')!=1: raise ValueError('Шаблон: version=1')
    name=str(t.get('name','')).strip()
    if not name or len(name)>150: raise ValueError('Укажите название шаблона')
    tid=t.get('id') or uuid.uuid4().hex
    if not isinstance(tid,str) or not KEY.fullmatch(tid): raise ValueError('Некорректный ID шаблона')
    fields=t.get('fields',[])
    if not isinstance(fields,list) or len(fields)>500: raise ValueError('До 500 полей в шаблоне')
    seen=set(); result=[]
    for f in fields:
        k=str(f.get('key','')).strip(); num=str(f.get('number','')).strip(); label=str(f.get('name','')).strip()
        if not KEY.fullmatch(k) or k in seen or not num or len(num)>40 or not label or len(label)>200: raise ValueError('У каждого поля уникальный key (латиница, цифры, _), номер и название')
        seen.add(k); b=f.get('box',[])
        if not isinstance(b,list) or len(b)!=4 or any(not isinstance(x,(int,float)) or not math.isfinite(x) or not 0<=x<=1 for x in b) or b[0]>=b[2] or b[1]>=b[3]: raise ValueError('Координаты поля '+k+' должны быть в диапазоне 0..1')
        result.append(dict(key=k,number=num,name=label,box=b))
    ref=t.get('reference')
    if ref is not None:
        if not isinstance(ref,dict) or ref.get('version')!=1: raise ValueError('Некорректный эталон линий')
        lines=ref.get('lines')
        if not isinstance(lines,list) or not 8<=len(lines)<=350: raise ValueError('Эталон: от 8 до 350 линий')
        for line in lines:
            if not isinstance(line,list) or len(line)!=4 or any(not isinstance(x,(int,float)) or not math.isfinite(x) or not 0<=x<=1 for x in line): raise ValueError('Некорректная опорная линия')
        ref={'version':1,'lines':lines}
    out=dict(version=1,id=tid,name=name,fields=result,settings=t.get('settings',{}),ocr=bool(t.get('ocr',False)))
    if ref is not None: out['reference']=ref
    return out
def path(tid):
    if not KEY.fullmatch(tid): raise ValueError('Некорректный ID шаблона')
    return ROOT/'data'/'templates'/(tid+'.json')
def save(t):
    t=validate(t); p=path(t['id']); p.parent.mkdir(parents=True,exist_ok=True)
    with LOCK:
        tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(t,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(p)
    return t
def get(tid):
    p=path(tid)
    if not p.exists(): p=ROOT/'examples'/(tid+'.json')
    return validate(json.loads(p.read_text(encoding='utf-8')))
def listing():
    ids={p.stem for d in [ROOT/'examples',ROOT/'data'/'templates'] for p in d.glob('*.json')}
    return sorted([dict(id=t['id'],name=t['name'],fields=len(t['fields'])) for t in (get(i) for i in ids)],key=lambda x:x['name'])
