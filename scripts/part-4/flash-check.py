# per cell: running extremum method; a flash transition = >25% of picture completes a >=10% rise (or fall) within a 3-frame window, alternating direction
import cv2,numpy as np,sys
def lum(f):
    c=cv2.VideoCapture(f);o=[]
    while 1:
        ok,v=c.read()
        if not ok:break
        v=v.astype(np.float32);l=np.where(v<=10,v/3295.,((v/255+.055)/1.055)**2.4)@np.float32([.0722,.7152,.2126]);o.append(cv2.resize(l.astype(np.float32),(30,53),interpolation=cv2.INTER_AREA))
    return np.stack(o)
def test(Y,blur=0,area=.25):
    if blur:Y=np.stack([cv2.GaussianBlur(y,(0,0),blur) for y in Y])
    seq=[]
    for k in range(1,len(Y)):
        a=Y[max(0,k-2):k];up=((Y[k]-a.min(0)>=.1)&(a.min(0)<.8)).mean();dn=((a.max(0)-Y[k]>=.1)&(Y[k]<.8)).mean()
        d=1 if up>area and up>=dn else -1 if dn>area else 0
        if d and (not seq or seq[-1][1]!=d):seq.append((k,d,round(float(max(up,dn)),2)))
    t=[q[0] for q in seq];w=[(sum(1 for x in t if k-23<=x<=k),k) for k in range(len(Y))];return max(w),seq
if __name__=='__main__':
    for f in sys.argv[1:]:
        Y=lum(f)
        for b in(0,1.5):
            m,s=test(Y,b);print(f,'blur',b,'worst transitions in 1 s:',m[0],'=',m[0]/2,'flashes, ends at',m[1]);print('  ',s)
