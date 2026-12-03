import traceback, base64, io, json, pathlib, webbrowser, threading, os, uuid, time, shutil, subprocess, csv
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import fitz, pdfplumber, cv2, numpy as np
import template_store as templates
import alignment as align
import tune_score
TUNE_LOCK=threading.Lock()
cv2.setNumThreads(1)
ROOT=pathlib.Path(__file__).parent
DOCS=OrderedDict(); LOCK=threading.Lock()

DEFAULTS={'gap':13,'length':35,'sensitivity':9,'min_width':12,'min_height':7,'fill':65,'filter':True,'deskew':True,'stamps':True,'debug':False,'mode':'auto','method':'both','anchors':True,'align':False,'align_rotate':True,'align_scale':True,'align_translate':True}
def settings(raw=None):
    out=DEFAULTS.copy()
    raw=raw or {}
    for k,lo,hi in [('gap',1,60),('length',10,100),('sensitivity',1,30),('min_width',3,100),('min_height',3,100),('fill',30,95)]:
        if k in raw: out[k]=max(lo,min(hi,int(raw[k])))
    for k in ('filter','deskew','stamps','debug','anchors','align','align_rotate','align_scale','align_translate'):
        if k in raw: out[k]=bool(raw[k])
    for k,allowed in [('mode',('auto','scan','vector')),('method',('both','components','intersections'))]:
        if raw.get(k) in allowed: out[k]=raw[k]
    return out

def intersection_boxes(hor,ver,opts):
    # Cluster junctions, then seek the nearest closed rectangular faces.
    cross=cv2.dilate(hor,np.ones((5,5),np.uint8)) & cv2.dilate(ver,np.ones((5,5),np.uint8))
    _,_,stats,cent=cv2.connectedComponentsWithStats(cross,connectivity=8)
    pts=[(int(round(x)),int(round(y))) for x,y in cent[1:]]
    if len(pts)>1200: return []
    hd=cv2.dilate(hor,np.ones((7,3),np.uint8)); vd=cv2.dilate(ver,np.ones((3,7),np.uint8))
    def H(x,a,y): return a>x and np.mean(hd[max(0,y-3):y+4,x:a].max(axis=0)>0)>.78
    def V(y,b,x): return b>y and np.mean(vd[y:b,max(0,x-3):x+4].max(axis=1)>0)>.78
    out=[]
    for x,y in pts:
        rights=sorted((a,b) for a,b in pts if a-x>=opts['min_width'] and abs(b-y)<=6)
        downs=sorted(((a,b) for a,b in pts if b-y>=opts['min_height'] and abs(a-x)<=6),key=lambda p:p[1])
        for a,_ in rights:
            if not H(x,a,y): continue
            for _,b in downs:
                if V(y,b,x) and V(y,b,a) and H(x,a,b):
                    out.append((x,y,a,b)); break
            else: continue
            break
    return out

def filter_boxes(boxes,enabled):
    def area(b): return (b[2]-b[0])*(b[3]-b[1])
    def overlap(a,b): return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    kept=[]; duplicates=0; parents=0
    for b in sorted(set(boxes),key=area):
        if any(overlap(a,b)/max(area(a),area(b))>.80 for a in kept): duplicates+=1; continue
        inside=[a for a in kept if overlap(a,b)>=.93*area(a) and area(a)<.80*area(b)]
        if enabled and len(inside)>=2 and sum(overlap(a,b) for a in inside)>=.65*area(b): parents+=1; continue
        kept.append(b)
    return kept,duplicates,parents

def scan_boxes(rgb,opts=None):
    opts=settings(opts)
    # Dark neutral ink: suppress colored stamps without changing original preview.
    dark=rgb.max(axis=2); gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    clean=np.maximum(gray,dark) if opts['stamps'] else gray
    bw=cv2.adaptiveThreshold(clean,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,opts['sensitivity'])
    h,w=bw.shape
    # Estimate small skew from long horizontal segments.
    lines=cv2.HoughLinesP(bw,1,np.pi/1800,80,minLineLength=w//4,maxLineGap=20)
    angles=[]
    if lines is not None:
        for x,y,a,b in np.asarray(lines).reshape(-1,4):
            angle=np.degrees(np.arctan2(b-y,a-x)); angle=(angle+90)%180-90
            if abs(angle)<5: angles.append(angle)
    angle=float(np.median(angles)) if angles else 0.
    M=cv2.getRotationMatrix2D((w/2,h/2),angle,1)
    if opts['deskew'] and abs(angle)>.15: bw=cv2.warpAffine(bw,M,(w,h),flags=cv2.INTER_NEAREST)
    else: angle=0.; M=cv2.getRotationMatrix2D((w/2,h/2),0,1)
    hor=cv2.morphologyEx(bw,cv2.MORPH_OPEN,np.ones((1,max(10,w//opts['length'])),np.uint8))
    ver=cv2.morphologyEx(bw,cv2.MORPH_OPEN,np.ones((max(10,h//(opts['length']+10)),1),np.uint8))
    hor=cv2.morphologyEx(hor,cv2.MORPH_CLOSE,np.ones((1,opts['gap']),np.uint8)); ver=cv2.morphologyEx(ver,cv2.MORPH_CLOSE,np.ones((opts['gap'],1),np.uint8))
    grid=cv2.dilate(hor|ver,np.ones((3,3),np.uint8))
    n,labels,stats,cent=cv2.connectedComponentsWithStats(255-grid, connectivity=8)
    boxes=[]
    for x,y,a,b,area in np.asarray(stats).reshape(-1,5)[1:]:
        if x==0 or y==0 or x+a>=w or y+b>=h or a<opts['min_width'] or b<opts['min_height'] or area<a*b*opts['fill']/100: continue
        # Require rectangular enclosure, exclude text cavities.
        
        boxes.append((int(x),int(y),int(x+a),int(y+b)))
    component_count=len(boxes)
    inter=intersection_boxes(hor,ver,opts) if opts['method']!='components' else []
    if opts['method']=='intersections': boxes=inter
    elif opts['method']=='both': boxes+=inter
    boxes,duplicates,parents=filter_boxes(boxes,opts['filter'])
    inv=cv2.invertAffineTransform(M)
    return sorted(boxes,key=lambda b:(round(b[1]/8),b[0])),M,inv,clean,grid,angle,hor,ver,dict(components=component_count,intersections=len(inter),duplicates=duplicates,parents=parents)

def ocr(clean,grid,M):
    exe=os.environ.get('TESSERACT_CMD') or shutil.which('tesseract')
    if not exe:
        candidate=pathlib.Path(os.environ.get('ProgramFiles',r'C:\Program Files'))/'Tesseract-OCR'/'tesseract.exe'
        if candidate.exists(): exe=str(candidate)
    if not exe: return [],'OCR не установлен: установите Tesseract (rus+eng+chi_sim).'
    try:
        langs=subprocess.run([exe,'--list-langs'],capture_output=True,text=True,timeout=15,check=True).stdout.splitlines()
        selected=[l for l in ['rus','eng','chi_sim'] if l in langs]
        if not selected: return [],'Нет языковых моделей rus/eng/chi_sim.'
        h,w=clean.shape; im=cv2.warpAffine(clean,M,(w,h),borderValue=255)
        im[grid>0]=255
        ok,png=cv2.imencode('.png',im)
        proc=subprocess.run([exe,'stdin','stdout','-l','+'.join(selected),'--psm','11','tsv'],input=png.tobytes(),capture_output=True,timeout=90,check=True,env={**os.environ,'OMP_THREAD_LIMIT':'2'})
        words=[]
        for r in csv.DictReader(io.StringIO(proc.stdout.decode('utf-8',errors='replace')),delimiter='\t'):
            if r.get('text','').strip() and float(r['conf'])>=0:
                x,y,a,b=[int(r[k]) for k in ['left','top','width','height']]; words.append((x,y,a,b,r['text'],float(r['conf'])))
        return words,'OCR: '+ '+'.join(selected)+ ('; отсутствуют: '+','.join(set(['rus','eng','chi_sim'])-set(selected)) if len(selected)<3 else '')
    except Exception as e: return [],'Ошибка OCR: '+str(e)

def extract_page(data,index,enable_ocr=False,opts=None,preview=True):
    opts=settings(opts); diagnostics=None; debug=None
    with fitz.open(stream=data,filetype='pdf') as doc:
        p=doc[index]; pix=p.get_pixmap(matrix=fitz.Matrix(2.5,2.5),alpha=False); words=p.get_text('words'); boxes=[]
        if opts['mode']!='scan' and p.get_drawings():
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                boxes=sorted(set(b for t in pdf.pages[index].find_tables() for b in t.cells),key=lambda b:(round(b[1],1),b[0]))
        note=''; mode='PDF'; cells=[]
        if boxes:
            cells=[{'id':i+1,'box':list(b),'text':p.get_textbox(fitz.Rect(b)).strip()} for i,b in enumerate(boxes)]
        elif opts['mode']!='vector':
            mode='OpenCV'; rgb=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,3); boxes,M,inv,clean,grid,angle,hor,ver,diagnostics=scan_boxes(rgb,opts)
            recognized,note=ocr(clean,grid,M) if enable_ocr else ([], 'OCR выключен'); sx=p.rect.width/pix.width; sy=p.rect.height/pix.height
            for i,(x,y,a,b) in enumerate(boxes):
                pts=cv2.transform(np.array([[[x,y],[a,y],[a,b],[x,b]]],dtype=np.float32),inv)[0]; pts[:,0]*=sx; pts[:,1]*=sy
                matched=[r for r in recognized if x<=r[0]+r[2]/2<a and y<=r[1]+r[3]/2<b]; matched.sort(key=lambda r:(round(r[1]/12),r[0]))
                text=' '.join(r[4] for r in matched); conf=round(sum(r[5] for r in matched)/len(matched),1) if matched else None
                cells.append({'id':i+1,'box':[float(pts[:,0].min()),float(pts[:,1].min()),float(pts[:,0].max()),float(pts[:,1].max())],'polygon':pts.tolist(),'text':text,'confidence':conf})
            words=recognized; note+=f' | наклон {angle:.2f}°'
            if opts['debug']:
                debug={}
                for name,mask,color in [('horizontal',hor,(230,50,40)),('vertical',ver,(30,180,60)),('junctions',cv2.dilate(hor,np.ones((5,5),np.uint8)) & cv2.dilate(ver,np.ones((5,5),np.uint8)),(200,40,220))]:
                    mask=cv2.warpAffine(mask,inv,(pix.width,pix.height),flags=cv2.INTER_NEAREST)
                    rgba=np.zeros((pix.height,pix.width,4),np.uint8); rgba[:,:,:3]=color; rgba[:,:,3]=mask
                    debug[name]='data:image/png;base64,'+base64.b64encode(cv2.imencode('.png',rgba)[1]).decode()
        else: note='Векторные ячейки не найдены' 
        return {'width':p.rect.width,'height':p.rect.height,'image':('data:image/png;base64,'+base64.b64encode(pix.tobytes('png')).decode()) if preview else None,'cells':cells,'words':len(words),'mode':mode,'note':note,'diagnostics':diagnostics,'debug':debug,'settings':opts}

def page_lines(p,opts):
    pix=p.get_pixmap(matrix=fitz.Matrix(1.5,1.5),alpha=False)
    rgb=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,3)
    return align.detect(rgb,opts)

def page_lines_for_data(data,index,opts):
    with fitz.open(stream=data,filetype="pdf") as doc: return page_lines(doc[index],opts)

def template_page(data,index,t,enable_ocr=False,preview=True):
    with fitz.open(stream=data,filetype='pdf') as doc:
        p=doc[index]; w,h=p.rect.width,p.rect.height; opts=settings(t.get('settings'))
        native=p.get_text('words'); pix=None; recognized=[]; note='Текстовый слой PDF' if native else 'OCR выключен'; ocr_ok=False
        ref=t.get('reference',{}).get('lines',[]); target=[]
        M=np.eye(2,3,dtype=np.float32); reg={'applied':False,'reason':'Автопривязка выключена','matrix':M.tolist()}
        if opts['anchors'] and (preview or opts['align']): target=page_lines(p,opts)
        if opts['align']:
            if not opts['anchors']: reg['reason']='Поиск опорных линий выключен'
            elif not ref: reg['reason']='Нет эталонных линий: захватите эталон на исходном бланке'
            else: M,reg=align.register(ref,target,opts['align_rotate'],opts['align_scale'],opts['align_translate'])
        reg.update(reference_count=len(ref),target_count=len(target),enabled=opts['align'])
        reg['status']='aligned' if reg['applied'] else ('not_requested' if not opts['align'] else ('already_aligned' if reg.get('score_before',0)>=.75 and reg.get('reason','').startswith('Шаблон уже') else 'needs_review'))
        if preview or (enable_ocr and not native): pix=p.get_pixmap(matrix=fitz.Matrix(2.5,2.5),alpha=False)
        if enable_ocr and not native:
            rgb=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,3)
            clean=np.max(rgb,axis=2) if opts['stamps'] else cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            recognized,note=ocr(clean,np.zeros(clean.shape,np.uint8),np.array([[1.,0.,0.],[0.,1.,0.]])); ocr_ok=note.startswith('OCR:')
        # Test word centers against transformed polygons, not their enclosing rectangles.
        native_pts=[]
        for r in native:
            pt=fitz.Point((r[0]+r[2])/2,(r[1]+r[3])/2)*p.rotation_matrix
            native_pts.append((pt.x/w,pt.y/h,r))
        cells=[]
        for i,f in enumerate(t['fields']):
            poly=np.asarray(align.field_poly(f['box'],M),np.float32)
            lo=poly.min(axis=0); hi=poly.max(axis=0); box=[float(lo[0]*w),float(lo[1]*h),float(hi[0]*w),float(hi[1]*h)]
            def inside(x,y): return cv2.pointPolygonTest(poly,(float(x),float(y)),False)>=0
            if native:
                if reg['applied']:
                    matched=[r for x,y,r in native_pts if inside(x,y)];matched.sort(key=lambda r:(round(r[1]/3),r[0]));text=' '.join(r[4] for r in matched)
                else: text=p.get_textbox(fitz.Rect(box)*p.derotation_matrix).strip()
                status='ok' if text else 'empty'; conf=None
            elif enable_ocr and ocr_ok:
                matched=[r for r in recognized if inside((r[0]+r[2]/2)/pix.width,(r[1]+r[3]/2)/pix.height)]; matched.sort(key=lambda r:(round(r[1]/12),r[0])); text=' '.join(r[4] for r in matched); conf=round(sum(r[5] for r in matched)/len(matched),1) if matched else None; status='ok' if text else 'unrecognized'
            else: text=''; conf=None; status='ocr_error' if enable_ocr else 'ocr_disabled'
            if reg['applied'] and (np.any(lo<-.003) or np.any(hi>1.003)): reg['status']='needs_review'
            cells.append(dict(id=i+1,key=f['key'],number=f['number'],name=f['name'],box=box,relative_box=[float(lo[0]),float(lo[1]),float(hi[0]),float(hi[1])],original_box=f['box'],polygon=(poly*[w,h]).tolist(),text=text,status=status,confidence=conf))
        if reg['status']=='needs_review' and reg['applied']: reg['reason']+='; часть полей за пределами страницы'
        result=dict(width=w,height=h,cells=cells,words=len(native) or len(recognized),mode='Шаблон',note=note+' | '+reg['reason'],template_id=t['id'],template_name=t['name'],settings=opts,alignment=reg)
        if preview:
            result['image']='data:image/png;base64,'+base64.b64encode(pix.tobytes('png')).decode()
            result['anchor_lines']=target;result['reference_lines']=align.line_transform(ref,M) if opts['anchors'] else []
        return result

def batch(data,t=None,enable=False,opts=None,indices=None):
    with fitz.open(stream=data,filetype='pdf') as doc:
        if doc.needs_pass: raise ValueError('PDF требует пароль')
        count=len(doc)
    indices=range(count) if indices is None else indices
    results=[]
    for i in indices:
        if not 0<=i<count: raise ValueError('Номер страницы вне диапазона')
        p=template_page(data,i,t,enable,False) if t else extract_page(data,i,enable,opts)
        p.pop('image',None);p.pop('debug',None);p['page']=i+1;results.append(p)
    return dict(version=1,template_id=t['id'] if t else None,template_name=t['name'] if t else None,page_count=count,pages=results)

class Handler(BaseHTTPRequestHandler):
    def respond(self,result,status=200):
        self.send_response(status); self.send_header('Content-Type','application/json; charset=utf-8'); self.end_headers(); self.wfile.write(json.dumps(result,ensure_ascii=False).encode())
    def do_GET(self):
        try:
            u=urlparse(self.path)
            if u.path=='/page':
                q=parse_qs(u.query); token=q['id'][0]; index=int(q['n'][0]); enable=q.get('ocr',['0'])[0]=='1'
                with LOCK: data=DOCS[token]; DOCS.move_to_end(token)
                t=json.loads(q.get('template',['null'])[0]); self.respond(template_page(data,index,templates.validate(t),enable) if t else extract_page(data,index,enable,json.loads(q.get('settings',['{}'])[0]))); return
            if u.path=='/api/v1/templates': self.respond(templates.listing()); return
            if u.path.startswith('/api/v1/templates/'):
                self.respond(templates.get(u.path.rsplit('/',1)[1])); return
            if u.path=='/api/v1/health': self.respond({'status':'ok','version':'0.3.3'}); return
            if u.path!='/': self.send_error(404); return
            self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8'); self.end_headers(); self.wfile.write((ROOT/'index.html').read_bytes())
        except Exception as e:
            traceback.print_exc()
            self.respond({'error':str(e)},400)
    def do_POST(self):
        try:
            u=urlparse(self.path); q=parse_qs(u.query)
            if u.path not in ('/parse','/api/v1/extract','/api/v1/templates','/api/v1/page','/api/v1/export','/api/v1/reference','/api/v1/tune'): self.send_error(404); return
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=50*1024*1024: raise ValueError('Лимит файла: 50 МБ')
            data=self.rfile.read(n)
            if u.path=='/api/v1/templates': self.respond(templates.save(json.loads(data))); return
            if u.path=='/api/v1/tune':
                request=json.loads(data); opts=settings(request.get('settings')); opts['debug']=False
                with LOCK: pdf=DOCS[request['id']]; DOCS.move_to_end(request['id'])
                i=int(request['page'])
                with TUNE_LOCK:
                    with fitz.open(stream=pdf,filetype='pdf') as doc:
                        if not 0<=i<len(doc): raise ValueError('Номер страницы вне диапазона')
                        # Fixed reference detector: candidate settings cannot alter scoring evidence.
                        lines=page_lines(doc[i],DEFAULTS)
                    if request.get('template') is not None:
                        t=templates.validate(request['template'])
                        result=template_page(pdf,i,t,False,preview=False)
                    else:
                        result=extract_page(pdf,i,False,opts,preview=False)
                    result['metrics']=tune_score.score(result['cells'],result['width'],result['height'],lines)
                    if not request.get('details'): result.pop('cells',None)
                    else: result['reference']={'version':1,'lines':page_lines_for_data(pdf,i,opts)}
                    result.pop('image',None);result.pop('debug',None)
                self.respond(result);return
            if u.path=='/api/v1/reference':
                request=json.loads(data)
                with LOCK: pdf=DOCS[request['id']];DOCS.move_to_end(request['id'])
                with fitz.open(stream=pdf,filetype='pdf') as doc:
                    i=int(request['page']);
                    if not 0<=i<len(doc):raise ValueError('Номер страницы вне диапазона')
                    lines=page_lines(doc[i],settings(request.get('settings')))
                if len(lines)<8:raise ValueError('Недостаточно линий для эталона')
                self.respond({'version':1,'lines':lines});return
            if u.path in ('/api/v1/page','/api/v1/export'):
                request=json.loads(data); t=templates.validate(request['template']) if request.get('template') else None
                with LOCK: pdf=DOCS[request['id']]; DOCS.move_to_end(request['id'])
                enable=bool(request.get('ocr',False)); opts=request.get('settings')
                if u.path=='/api/v1/page':
                    i=int(request['page']); self.respond(template_page(pdf,i,t,enable) if t else extract_page(pdf,i,enable,opts)); return
                self.respond(batch(pdf,t,enable,opts)); return
            if u.path=='/api/v1/extract':
                t=templates.get(q['template'][0]) if q.get('template') else None
                
                if t:
                    t['settings']=dict(t.get('settings',{}))
                    for key in ('anchors','align','align_rotate','align_scale','align_translate'):
                        if key in q: t['settings'][key]=q[key][0]=='1'
                enable=q.get('ocr',['0'])[0]=='1'; indices=[int(x)-1 for x in q['pages'][0].split(',')] if q.get('pages') else None
                self.respond(batch(data,t,enable,t.get('settings') if t else None,indices)); return
            with fitz.open(stream=data,filetype='pdf') as doc:
                if doc.needs_pass: raise ValueError('PDF требует пароль')
                count=len(doc)
            token=uuid.uuid4().hex
            with LOCK:
                DOCS[token]=data
                while len(DOCS)>4: DOCS.popitem(last=False)
            self.respond({'id':token,'count':count})
        except Exception as e:
            traceback.print_exc()
            self.respond({'error':str(e)},400)
if __name__=='__main__':
    server=ThreadingHTTPServer((os.environ.get('PDF_VIEWER_HOST','0.0.0.0'),8765),Handler)
    threading.Timer(.5,lambda:webbrowser.open('http://127.0.0.1:8765')).start()
    print(f'PDF Cell Viewer v0.3.3: http://127.0.0.1:8765 | PID {os.getpid()}',flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nServer interrupted (KeyboardInterrupt / Ctrl+C signal).',flush=True)
    finally:
        server.server_close()
