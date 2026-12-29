# Present -> ink at the double clutch pose -> color bursts back from the net. Works from picture 2 or from the last clip frame.
import cv2,numpy as np
R='film-files/';W,H=480,848
rng=np.random.default_rng(5);yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
ease=lambda t:(lambda t:t*t*(3-2*t))(np.clip(t,0,1))
def noise(*sc):
    o=np.zeros((H,W),np.float32)
    for s,w in sc:
        n=cv2.resize(rng.normal(size=(int(H/s)+3,int(W/s)+3)).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC);o+=w*n/n.std()
    return o/o.std()
N3=noise((14,1),(4,.5));INK=np.float32([42,44,46])
def cam(im,z,px,py):
    w,h=W/z,H/z;x=np.clip(px*W-w/2,0,W-w);y=np.clip(py*H-h/2,0,H-h)
    return cv2.warpAffine(im,np.float32([[z,0,-x*z],[0,z,-y*z]]),(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
def layer(a,b,f,p,edge=1.):
    r=f.min()-.05+(f.max()-f.min()+.25)*p;m=np.clip((r-f)/.045,0,1)[...,None]
    e=np.exp(-((r-f-.01)/.035)**2)*edge+.35*edge*np.exp(-((r-f-.09)/.07)**2);e=np.clip(e*(.75+.25*N3),0,1)[...,None]
    o=a*(1-m)+b*m;return o*(1-.86*e)+INK*.86*e
fo=cv2.imread(R+'part-2/2-the-face-off.png');fo=cv2.resize(fo,(1530,2720))
A=cv2.imread(R+'part-2/climax-v2/a-past-the-defender.png')
X0,Y0,CW=1156,949,270.;SC=W/CW
hoop=cv2.warpAffine(fo,np.float32([[SC,0,-X0*SC],[0,SC,-Y0*SC]]),(W,H),flags=cv2.INTER_CUBIC)
bx,by,br=int(850+328*1.4167),int(850+678*1.4167),80
ball=cv2.resize(A[by-br:by+br,bx-br:bx+br],(142,142),interpolation=cv2.INTER_AREA).astype(np.float32);bm=np.zeros((142,142),np.float32);cv2.circle(bm,(71,71),69,1,-1,cv2.LINE_AA)
NX,NY=(850+297*1.4167-X0)*SC,(850+255*1.4167-Y0)*SC          # the net
def pres(i):
    # the present-day hoop, the net snaps, the ball drops out below
    t=i/24.;o=hoop.astype(np.float32);sw=np.exp(-t*3.2)*np.cos(t*15)
    d=np.exp(-((xx-NX)/75)**2)*np.clip((yy-(NY-70))/40,0,1)*np.exp(-((yy-NY-20)/85)**2)
    o=cv2.remap(o,(xx+9*sw*d).astype(np.float32),(yy-26*sw*d).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    y=NY+80+120*t+330*t*t
    if y<H+80:
        a=-i*7;M=cv2.getRotationMatrix2D((71,71),a,1);s=cv2.warpAffine(ball,M,(142,142),borderMode=cv2.BORDER_REPLICATE)
        x=int(NX-71);y0=int(y-71);y1=min(y0+142,H);k=y1-y0
        if k>0:m=bm[:k,:,None];o[y0:y1,x:x+142]=o[y0:y1,x:x+142]*(1-m)+s[:k]*m
    return cam(np.clip(o,0,255).astype(np.uint8),1.12-.12*ease(t/1.6),NX/W,.5)
def to_ink(a,b,n=22):
    # b: list of ink frames starting at the same pose; ink spreads out of the ball
    f=np.hypot((xx-145)/W,(yy-383)/H);f=f/f.max()+.10*noise((110,1),(40,.4),(14,.08));V=[]
    for i in range(n):V.append(np.clip(layer(a[min(i,len(a)-1)].astype(np.float32),b[i].astype(np.float32),f,(i//2*2+1)/(n-1),.75 if i<n-3 else .3),0,255).astype(np.uint8))
    return V
def burst(ink,n=16,c=None):
    c=np.float32(c);a=np.arctan2(yy-c[1],xx-c[0]);r=np.hypot(xx-c[0],yy-c[1]);sp=sum(w*np.cos(a*k+f) for k,w,f in((5,.5,.4),(9,.35,1.2),(14,.3,.9),(23,.2,2.)))
    cols=[np.float32(q) for q in((38,104,232),(200,228,243),(46,46,130),(178,196,170))];dr=[(rng.uniform(0,6.28),rng.uniform(.75,1.5),rng.uniform(5,20),cols[rng.integers(0,3)]) for _ in range(46)];V=[]
    for i in range(n):
        t=i/(n-1);F=1500*(1-(1-t)**1.6)+30;o=ink[min(i,len(ink)-1)].astype(np.float32);f=r/(1+.17*sp);p=pres(i).astype(np.float32)
        for k,cl in enumerate(cols+[None]):
            m=np.clip((F-k*88*min(1,.3+2*t)-f)/1.6,0,1)[...,None];o=o*(1-m)+(p if cl is None else cl)*m
        im=np.ascontiguousarray(np.clip(o,0,255).astype(np.uint8))
        for an,v,s,cl in dr:
            d=F*v*.8+40;cv2.circle(im,(int(c[0]+d*np.cos(an)),int(c[1]+d*np.sin(an))),max(1,int(s*(1+.4*t))),[float(q) for q in cl],-1,cv2.LINE_AA)
        s=max(0,1-i/7.)**2;z=1+.08*s;V.append(cv2.warpAffine(im,np.float32([[z,0,c[0]*(1-z)+14*s*rng.uniform(-1,1)],[0,z,c[1]*(1-z)+14*s*rng.uniform(-1,1)]]),(W,H),borderMode=cv2.BORDER_REFLECT))
    return V
def build(before,T,tail=30):
    """before: present frames at the pose (last ones), T: graded ink frames (0-based)"""
    # slow float from frame 45 to 65, then the finish at normal speed, pushing in on the hoop
    ix=list(np.arange(45,66,.62))+list(np.arange(66,97,1.))
    src=[T[int(x)] for x in ix];k0=len(np.arange(45,66,.62))
    def pc(j,im):
        t=ease((j-k0-12)/(len(ix)-k0-13));return cam(im,1+.75*t,.5+.06*t,.5-.24*t)
    S=[pc(j,im) for j,im in enumerate(src)]
    V=to_ink(before,S);V+=S[len(V):];n1=len(V)
    # net position in the pushed-in ink frame
    z=1.75;w,h=W/z,H/z;x=np.clip(.56*W-w/2,0,W-w);y=np.clip(.26*H-h/2,0,H-h);c=((262-x)*z,(262-y)*z)
    V+=burst([cam(T[q],1.75,.56,.26) for q in (97,98,99,100)],21,c);n2=len(V)
    V+=[pres(21+i) for i in range(tail)]
    return V,n1,n2,ix
