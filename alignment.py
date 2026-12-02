"""Line-only template registration. Coordinates are normalized to displayed page."""
import cv2, numpy as np
W,H=720,1020
SIZE=(W,H)

def detect(rgb,opts=None):
    opts=opts or {}; im=cv2.resize(rgb,SIZE,interpolation=cv2.INTER_AREA)
    gray=np.max(im,axis=2) if opts.get('stamps',True) else cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    bw=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,int(opts.get('sensitivity',9)))
    lines=cv2.HoughLinesP(bw,1,np.pi/720,45,minLineLength=65,maxLineGap=max(8,int(opts.get('gap',13))))
    result=[]
    if lines is not None:
        for x,y,a,b in lines.reshape(-1,4):
            dx,dy=abs(a-x),abs(b-y)
            if (dx>=70 and dy<=dx*.14) or (dy>=85 and dx<=dy*.14):
                result.append([int(x)/W,int(y)/H,int(a)/W,int(b)/H])
    return sorted(result,key=lambda r:-((r[0]-r[2])**2+(r[1]-r[3])**2))[:350]

def mask(lines):
    m=np.zeros((H,W),np.uint8)
    for x,y,a,b in lines: cv2.line(m,(round(x*W),round(y*H)),(round(a*W),round(b*H)),255,1)
    return m

def transform(pts,M):
    a=np.asarray(pts,np.float32).reshape(-1,2)*[W,H]
    return ((a@M[:,:2].T+M[:,2])/[W,H]).tolist()

def line_transform(lines,M):
    if not lines:return []
    return np.array(transform(np.array(lines).reshape(-1,2),M)).reshape(-1,4).tolist()

def field_poly(box,M):
    x,y,a,b=box
    return transform([[x,y],[a,y],[a,b],[x,b]],M)

def quality(ref,target,M):
    warped=cv2.warpAffine(ref,M,SIZE,flags=cv2.INTER_NEAREST)
    if not warped.any() or not target.any(): return 0.,0.,0.
    d=cv2.distanceTransform(255-target,cv2.DIST_L2,3)
    e=cv2.distanceTransform(255-warped,cv2.DIST_L2,3)
    a=float(np.mean(d[warped>0]<=4)); b=float(np.mean(e[target>0]<=4))
    return 2*a*b/max(a+b,1e-8),a,b

def register(ref_lines,target_lines,rotate=True,scale=True,translate=True):
    I=np.eye(2,3,dtype=np.float32); ref=mask(ref_lines); target=mask(target_lines)
    base,_,_=quality(ref,target,I)
    info=dict(applied=False,score_before=round(base,3),score_after=round(base,3),reason='',matrix=I.tolist())
    if min(len(ref_lines),len(target_lines))<8:
        info['reason']='Недостаточно опорных линий'; return I,info
    if not (rotate or scale or translate):
        info['reason']='Все компоненты подгонки выключены';return I,info
    # Smooth distance fields provide an attraction basin for partially interrupted lines.
    best=I.copy(); bestscore=base
    for sigma in (14,7,3):
        def field(m):
            d=cv2.distanceTransform(255-m,cv2.DIST_L2,3)
            return np.exp(-0.5*(d/sigma)**2).astype(np.float32)
        try:
            _,raw=cv2.findTransformECC(field(ref),field(target),best.copy(),cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,1e-4),None,5)
        except cv2.error: continue
        # Decompose affine into rotation, independent x/y scale and center shift; omit shear.
        A=raw[:,:2]; angle=float(np.arctan2(A[1,0]-A[0,1],A[0,0]+A[1,1])); c,s=np.cos(angle),np.sin(angle)
        R=np.array([[c,-s],[s,c]]); S=np.diag(R.T@A); center=np.array([W/2,H/2]); delta=A@center+raw[:,2]-center
        if not np.isfinite(raw).all() or abs(angle)>np.deg2rad(9) or np.any(S<.78) or np.any(S>1.22) or np.any(np.abs(delta)>[W*.16,H*.16]): continue
        B=(R if rotate else np.eye(2))@np.diag(S if scale else [1,1]); shift=(delta if translate else np.zeros(2))+center-B@center
        M=np.column_stack([B,shift]).astype(np.float32); q,a,b=quality(ref,target,M)
        # Allow coarse iteration even if fine score has not improved, but retain best separately.
        if q>bestscore:best,bestscore=M,q
    info['score_candidate']=round(bestscore,3)
    if bestscore<.65 or (bestscore-base<.018 and base<.75):
        info['reason']='Недостаточное совпадение линий; исходный шаблон сохранён';return I,info
    if bestscore-base<.018:
        info['reason']='Шаблон уже совпадает или улучшение незначительно';return I,info
    A=best[:,:2];center=np.array([W/2,H/2]);delta=A@center+best[:,2]-center
    info.update(applied=True,score_after=round(bestscore,3),matrix=best.tolist(),reason='Привязка выполнена',angle_deg=round(float(np.degrees(np.arctan2(A[1,0],A[0,0]))),3),scale_x=round(float(np.linalg.norm(A[:,0])),4),scale_y=round(float(np.linalg.norm(A[:,1])),4),shift_x=round(float(delta[0]/W),4),shift_y=round(float(delta[1]/H),4))
    return best,info
