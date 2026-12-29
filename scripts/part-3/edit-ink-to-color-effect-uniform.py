# The memory is drawn into the mala, the beads form a ring, and color bursts out of it into the present.
import cv2,numpy as np
W,H=480,848
P=cv2.imread('film-files/part-3/2-eyes-closed.png')
ease=lambda t:(lambda t:t*t*(3-2*t))(np.clip(t,0,1));out=lambda t:1-(1-np.clip(t,0,1))**3
yy,xx=np.mgrid[0:H,0:W].astype(np.float32);rng=np.random.default_rng(11)
B=np.float32([(162,289),(187,284),(212,295),(234,314),(250,340),(260,369),(264,400),(264,433),(260,464),(251,492),(233,514),(211,526)])
X3=np.float32([(140,304),(185,513),(171,490)]);XT=[0,11,11]
TG=np.float32([(290,765),(280,788),(256,786),(232,764),(211,734),(197,702),(187,668),(186,638),(206,618)])
C=np.float32([240,540]);RR=88.
ang0=np.arctan2(B[0,1]-400,B[0,0]-205)
RING=lambda th:np.stack([C[0]+RR*np.cos(th),C[1]+RR*np.sin(th)],1)
def noise(*sc):
    o=np.zeros((H,W),np.float32)
    for s,w in sc:
        n=cv2.resize(rng.normal(size=(int(H/s)+3,int(W/s)+3)).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC);o+=w*n/n.std()
    return o/o.std()
def view(k):
    # camera on the present picture: 0 = close on the wrist, 1 = the whole picture
    w=620*(1530/620)**k;x=185*(1-k)*(1 if k<1 else 0);h=w*848/480
    x1,y1=(1530-w)*(185/(1530-620)) if k<1 else 0,2720-h if k<1 else 0
    M=np.float32([[W/w,0,-x1*W/w],[0,W/w,-max(y1,0)*W/w]])
    return cv2.warpAffine(P,M,(W,H),flags=cv2.INTER_AREA if w>900 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def build(last,paper,N1=30,N2=14,N3=48):
    ink=np.float32([40,42,44]);bm=np.zeros((H,W),np.uint8)
    for x,y in list(B)+[tuple(q) for q in X3]+[(216,549),(218,569)]:cv2.circle(bm,(int(x),int(y)),19,255,-1)
    cv2.fillPoly(bm,[np.int32([(205,565),(229,565),(250,668),(188,668)])],255)
    src=cv2.inpaint(last,bm,5,cv2.INPAINT_TELEA).astype(np.float32);pap=paper.astype(np.float32);V=[]
    spr=[];ty0,ty1,tx0,tx1=536,670,186,252;tp=last[ty0:ty1,tx0:tx1].astype(np.float32);tm=(np.abs(tp-src[ty0:ty1,tx0:tx1]).max(2)>30).astype(np.uint8);tm=cv2.morphologyEx(tm,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));tm[:4]=0;tm=cv2.GaussianBlur(tm.astype(np.float32),(0,0),.7)
    for x,y in list(B)+list(X3):
        r=17;s=cv2.getRectSubPix(last,(2*r+1,2*r+1),(float(x),float(y)));m=np.zeros((2*r+1,2*r+1),np.float32);cv2.circle(m,(r,r),r-1,1,-1,cv2.LINE_AA);spr.append((s.astype(np.float32),m))
    def bead(im,k,p,sc=1.):
        s,m=spr[k];n=int(round(s.shape[0]*sc))|1;s=cv2.resize(s,(n,n));m=cv2.resize(m,(n,n))[...,None]
        x,y=int(round(p[0]-n/2)),int(round(p[1]-n/2));x0,y0,x1,y1=max(x,0),max(y,0),min(x+n,W),min(y+n,H)
        if x1<=x0 or y1<=y0:return
        a=slice(y0-y,y1-y),slice(x0-x,x1-x);im[y0:y1,x0:x1]=im[y0:y1,x0:x1]*(1-m[a])+s[a]*m[a]
    nz=noise((60,1),(22,.45),(8,.15));n2=noise((14,1),(5,.5))
    th=np.linspace(ang0,ang0+2*np.pi*11/12,12)
    for i in range(N1):
        q=i//2*2;t=q/(N1-2);u=ease(t);c=np.float32([205,400])*(1-u)+C*u
        dx,dy=xx-c[0],yy-c[1];r=np.hypot(dx,dy);k=1-.62*u
        sw=2.6*u*np.exp(-r/320);co,si=np.cos(sw),np.sin(sw);z=1/max(k,.02)
        mx=(dx*co-dy*si)*z+205;my=(dx*si+dy*co)*z+400
        w=cv2.remap(src,mx.astype(np.float32),my.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        kk=1-ease(t*1.02);R=760*kk**1.35-6;f=r+nz*(8+30*kk);m=np.clip((R-f)/7,0,1)[...,None]
        e=np.clip(np.exp(-((R-f)/(7+26*kk))**2)*(.8+.2*n2),0,1)[...,None]*(1 if t<.97 else 0)
        dark=np.clip(u*1.35-.5,0,.8);w=w*(1-dark)+ink*dark
        o=pap*(1-m)+w*m;o=o*(1-.85*e)+ink*.85*e
        pos=B*(1-u)+RING(th+1.9*u)*u
        for j in range(3):
            if u<.75:bead(o,12+j,X3[j]*(1-u)+pos[XT[j]]*u,1-u)
        if u<.8:
            # the tassel hangs from the lowest bead and shrinks away
            z=1-u/.8;ax,ay=B[11][0]-tx0,B[11][1]-ty0;M=np.float32([[z,0,pos[11][0]-ax*z],[0,z,pos[11][1]-ay*z]])
            c2=cv2.warpAffine(tp,M,(W,H),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE);a2=cv2.warpAffine(tm,M,(W,H))[...,None];o[:]=o*(1-a2)+c2*a2
        for j in range(12):bead(o,j,pos[j])
        V.append(o)
    for i in range(N2):
        # only the mala on empty paper: one heartbeat
        b=.13*np.exp(-((i-6)/2.)**2);o=pap.copy();p=RING(th+1.9+.05*i);p=C+(p-C)*(1+b)
        for j in range(12):bead(o,j,p[j],1+b)
        V.append(o)
    a=np.arctan2(yy-C[1],xx-C[0]);r=np.hypot(xx-C[0],yy-C[1])
    sp=sum(w*np.cos(a*k+f) for k,w,f in((5,.5,1.),(9,.35,2.2),(14,.3,.4),(23,.2,3.)))
    cols=[np.float32(c) for c in((38,104,232),(200,228,243),(46,46,130),(178,196,170))]
    drops=[(rng.uniform(0,2*np.pi),rng.uniform(.75,1.5),rng.uniform(5,20),cols[rng.integers(0,3)]) for _ in range(46)]
    pb=np.zeros((H,W),np.uint8)
    for x,y in TG:cv2.circle(pb,(int(x),int(y)),19,255,-1)
    clean=cv2.inpaint(view(0),pb,5,cv2.INPAINT_TELEA).astype(np.float32)
    end=RING(th+1.9+.05*N2)
    for i in range(N3):
        t=i/19.;k=ease((i-14)/(N3-15));g=np.clip((i-9)/4,0,1);pres=view(k).astype(np.float32) if i>=13 else clean*(1-g)+view(0)*g;F=1300*(1-(1-min(t,1))**1.7)+24
        if i<20:
            o=V[-1]*0+pap;f=r/(1+.17*sp)
            for n,cl in enumerate(cols+[None]):
                m=np.clip((F-n*92*min(1,.3+2*t)-f)/1.6,0,1)[...,None];o=o*(1-m)+(pres if cl is None else cl)*m
            im=np.ascontiguousarray(np.clip(o,0,255).astype(np.uint8))
            for an,v,s,cl in drops:
                d=F*v*.8+40;x,y=C[0]+d*np.cos(an),C[1]+d*np.sin(an);cv2.circle(im,(int(x),int(y)),max(1,int(s*(1+.4*t))),[float(q) for q in cl],-1,cv2.LINE_AA)
            o=im.astype(np.float32)
            if i<14:
                u=ease(i/12)
                for j in range(12):bead(o,j,end[j]*(1-u)+TG[min(8,int(j*9/12))]*u,1-.1*u)
            s=max(0,1-i/9.)**2;z=1.0+.09*s;M=np.float32([[z,0,C[0]*(1-z)+14*s*rng.uniform(-1,1)],[0,z,C[1]*(1-z)+14*s*rng.uniform(-1,1)]])
            o=cv2.warpAffine(o,M,(W,H),borderMode=cv2.BORDER_REFLECT)
        else:o=pres
        V.append(o)
    return [np.clip(v,0,255).astype(np.uint8) for v in V]
if __name__=='__main__':
    V=build(cv2.imread('/tmp/p/mw.png'),cv2.imread('/tmp/p/m1/105.png'));print(len(V))
    t=[cv2.putText(cv2.resize(V[i],(200,353)),str(i),(3,20),0,.6,(0,0,255),2) for i in list(range(0,32,3))+[37]+list(range(44,66,2))+[72]]
    while len(t)%8:t.append(t[0]*0)
    cv2.imwrite('/tmp/p/ml.jpg',np.vstack([np.hstack(t[k:k+8]) for k in range(0,len(t),8)]))
