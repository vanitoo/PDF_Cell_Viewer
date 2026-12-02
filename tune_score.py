"""Geometry-only score. Not a measure of semantic or OCR correctness."""
import cv2
import numpy as np
import alignment as align


def score(cells, width, height, lines):
    w,h=align.SIZE
    evidence=np.zeros((h,w),np.uint8)
    for x,y,a,b in lines:
        cv2.line(evidence,(round(x*w),round(y*h)),(round(a*w),round(b*h)),255,1)
    edges=np.zeros_like(evidence)
    occupied=np.zeros_like(evidence,dtype=np.uint16)
    clean=[]
    for cell in cells:
        points=cell.get('polygon')
        if points is None:
            x,y,a,b=cell['box'];points=[[x,y],[a,y],[a,b],[x,b]]
        pts=np.round(np.asarray(points)*[w/width,h/height]).astype(np.int32)
        cv2.polylines(edges,[pts],True,255,1)
        x,y,bw,bh=cv2.boundingRect(pts)
        x0,y0=max(0,x),max(0,y);x1,y1=min(w,x+bw),min(h,y+bh)
        if x1<=x0 or y1<=y0:continue
        local=np.zeros((y1-y0,x1-x0),np.uint8)
        cv2.fillConvexPoly(local,pts-[x0,y0],1)
        # Ignore the common edge of adjacent cells when measuring overlap.
        local=cv2.erode(local,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
        occupied[y0:y1,x0:x1]+=local
        clean.append(cell)
    if not evidence.any() or not edges.any():return dict(score=0.,precision=0.,recall=0.,overlap=0.,cells=len(clean),evidence_lines=len(lines))
    d1=cv2.distanceTransform(255-evidence,cv2.DIST_L2,3)
    d2=cv2.distanceTransform(255-edges,cv2.DIST_L2,3)
    precision=float(np.mean(d1[edges>0]<=4))
    recall=float(np.mean(d2[evidence>0]<=4))
    overlap=float(np.count_nonzero(occupied>1)/max(1,np.count_nonzero(occupied)))
    f1=2*precision*recall/max(precision+recall,1e-8)
    return dict(score=round(max(0.,f1-.65*overlap),5),precision=round(precision,5),recall=round(recall,5),overlap=round(overlap,5),cells=len(clean),evidence_lines=len(lines))
