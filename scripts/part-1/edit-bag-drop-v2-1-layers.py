import cv2,numpy as np
W,Hh=1080,1920;s=W/1530
a=cv2.resize(cv2.imread('bagflag.png'),(W,Hh),interpolation=cv2.INTER_AREA);af=a.astype(np.float32)
bag=np.load('bagmask0.npy');hsv=cv2.cvtColor(a,cv2.COLOR_BGR2HSV);H,S,V=[c.astype(int) for c in cv2.split(hsv)]
C=(np.float32([(75,490),(903,130),(1134,668),(311,1030)])/2+np.float32([30,1160]))*s
Y,X=np.mgrid[:Hh,:W]
fl=np.zeros((Hh,W),np.uint8);cv2.fillConvexPoly(fl,np.round(C).astype(np.int32),1)
P=np.array([385,848.]) # where the ring hangs in the zipper pull
# ring: light grey-brown metal near the flag corner, not the zipper pull itself
c0=(np.array([970,155])/2+[30,1160])*s;r=np.hypot(X-c0[0],Y-c0[1]);ring=((r>21)&(r<34)&(V>95)&(S<75)&(X-Y<-455)).astype(np.uint8)
ring=cv2.morphologyEx(ring,cv2.MORPH_CLOSE,np.ones((3,3)));flag=((fl|ring)>0).astype(np.uint8)
hole=np.hypot(X-(880/2+30)*s,Y-(229/2+1160)*s)<9.5;flag[hole&(V<70)]=0
# bag without flag: strap and side painted on under the flag
B=af.copy();bm=bag.copy();und=cv2.dilate(((fl|ring)>0).astype(np.uint8),np.ones((7,7)))
B[(und==1)]=(26,29,31)
stripe=np.array([[300,700],[420,780],[425,900],[345,960],[305,1040],[262,1160],[232,1190],[165,1180],[185,1060],[235,880],[258,770]],np.int32)
side=np.array([[372,800],[430,830],[440,1165],[300,1145],[318,1010],[335,900]],np.int32)
q=np.zeros_like(bm);cv2.fillPoly(q,[side],1);u2=(q==1)&(und==1);bm[u2]=1;B[u2]=(34,38,44)
q[:]=0;cv2.fillPoly(q,[stripe],1);u1=(q==1)&(und==1);bm[u1]=1;B[u1]=(26,29,30)
bm[(und==1)&~(u1|u2)]=0
# metal parts and handle details belong to the bag
bm[(np.abs(X-405)<42)&(np.abs(Y-822)<48)&(V>70)&(und==0)]=1;bm[(np.abs(X-558)<20)&(np.abs(Y-1235)<38)]=1
tail=np.zeros_like(bm);cv2.fillPoly(tail,[np.array([[128,1455],[190,1420],[215,1385],[208,1430],[185,1455],[140,1480]],np.int32)],1);t=(tail==1)&((bm==0)|(V>75));bm[t]=1;B[t]=(26,29,30)
bm=cv2.morphologyEx(bm,cv2.MORPH_CLOSE,np.ones((5,5)))
cl=cv2.morphologyEx(bm,cv2.MORPH_CLOSE,np.ones((31,31)));zz=(cl==1)&(bm==0)&(X>300)&(X<430)&(Y>1070)&(Y<1190);bm[zz]=1
g=cv2.GaussianBlur(af[40:440,20:420].mean(2),(0,0),0.1);gr=(g-cv2.GaussianBlur(g,(0,0),6));GR=np.pad(gr,((0,Hh-400),(0,W-400)),'symmetric')[...,None]
B[(u1|u2)]+=GR[(u1|u2)]*.7
# hand and arm
arm=((H>4)&(H<20)&(S>75)&(V>70)&(X>470)&(X<840)&(Y<570)).astype(np.uint8);arm[(X>855)]=0
arm=cv2.morphologyEx(arm,cv2.MORPH_CLOSE,np.ones((9,9)));n,l,st,_=cv2.connectedComponentsWithStats(arm);arm=(l==1+st[1:,4].argmax()).astype(np.uint8)
# dust
du=((V>175)&(S<75)&(H<45)).astype(np.uint8);z=np.zeros_like(du);cv2.fillPoly(z,[np.array([[60,1335],[380,1390],[520,1540],[400,1560],[160,1540],[60,1400]],np.int32)],1);cv2.fillPoly(z,[np.array([[720,1535],[830,1450],[850,1395],[1005,1330],[1005,1440],[960,1490],[880,1520]],np.int32)],1)
du=cv2.morphologyEx(du*z,cv2.MORPH_CLOSE,np.ones((5,5)))
# clean background
bg=af.copy()
m=cv2.dilate(arm,np.ones((9,9)));sm=cv2.inpaint(cv2.resize(a,(270,480)),cv2.resize(m,(270,480),interpolation=cv2.INTER_NEAREST),5,cv2.INPAINT_TELEA);sm=cv2.GaussianBlur(cv2.resize(sm,(W,Hh)),(0,0),8).astype(np.float32);bg[m==1]=(sm+GR)[m==1]
m2=cv2.dilate(((bag|flag|bm)>0).astype(np.uint8),np.ones((9,9)));m3=cv2.dilate(du,np.ones((9,9)))
# fence behind the bag from the free fence at the left, ground from the free court
for y in range(600,1100):
    xs=np.where(m2[y]==1)[0]
    if len(xs):
        if y>=833:continue
        free=[x for x in range(0,150) if m2[y,x]==0];L=len(free) if free else 0
        src=np.arange(0,max(L,40));bg[y,xs]=af[y,src[xs%len(src)]]
PER=22.5;mx=(5+np.mod(X-5,PER)).astype(np.float32);tile=cv2.remap(af,mx,Y.astype(np.float32),cv2.INTER_LINEAR);ft=(m2==1)&(Y>=833)&(Y<1066);bg[ft]=tile[ft]
post=np.median(af[850:890,241:250].reshape(-1,3),0);pq=(m2==1)&(Y>=833)&(Y<1024)&(X>=240)&(X<250);bg[pq]=(post+GR*.5)[pq]
crt=np.median(af[1580:1700,350:800].reshape(-1,3),0);print('court',crt)
lnL=Y<(1555+X*(190/440)-20);lnR=Y<(1745-(X-440)*(262/640)-25);zone=(X>50)&(X<885)&(Y>1310)&lnL&(lnR|(X<440));zone&=~((X>855)&(Y<1385));gm=(((m2|m3)==1)&(Y>=1066))|zone;gm&=~((X>866)&(Y<1385));bg[gm]=(crt+GR*1.0+0)[gm] if True else 0
w=cv2.GaussianBlur(gm.astype(np.float32),(0,0),3)[...,None]
bb=cv2.GaussianBlur(bg,(0,0),3);edge=((w>.05)&(w<.95));bg=np.where(edge&(Y[...,None]>1066),bb+GR*.6,bg)
# white line behind the bag
for y in range(1066,1082):bg[y,70:900][m2[y,70:900]==1]=af[y,60] if 1066<=y<1074 else bg[y+14,70:900][m2[y,70:900]==1]
toe=np.zeros_like(bm);cv2.fillPoly(toe,[np.array([[880,1192],[850,1215],[815,1265],[792,1310],[790,1345],[815,1366],[880,1372]],np.int32)],1);tq=(toe==1)&(m2==1);bg[tq]=(np.array([225,238,243])+GR*.6)[tq]
# --- repaint the strap and the side of the bag where the big flag was
SS=4
def curve(p,n=40):                                     # smooth line through points
    p=np.array(p,float);q=np.vstack([2*p[0]-p[1],p,2*p[-1]-p[-2]]);o=[]
    for i in range(1,len(q)-2):
        t=np.linspace(0,1,n,endpoint=False)[:,None];a0,b0,c0_,d0=q[i-1],q[i],q[i+1],q[i+2]
        o.append(.5*((2*b0)+(c0_-a0)*t+(2*a0-5*b0+4*c0_-d0)*t*t+(3*b0-a0-3*c0_+d0)*t**3))
    return np.vstack(o+[p[-1:]])
def poly(*cs):
    m=np.zeros((400*SS,320*SS),np.uint8);p=(np.vstack(cs)-[140,800])*SS;cv2.fillPoly(m,[np.round(p).astype(np.int32)],255)
    o=np.zeros((H0,W),np.float32);o[800:1200,140:460]=cv2.resize(m,(320,400),interpolation=cv2.INTER_AREA)/255.;return o
H0=Hh
R=(((X>294)&(X<313)&(Y>1090)&(Y<1129))|(cv2.dilate(und,np.ones((9,9)))==1)|((X>335)&(X<428)&(Y>862)&(Y<1127))|((np.hypot(X-364,Y-874)<44)&(Y>838)&(X<408))|((X>300)&(X<424)&(Y>1040)&(Y<1127)&(X<370+(1127-Y)*.75))).astype(np.uint8)
outer=curve([(272,824),(268,836),(252,893),(233,960),(212,1030),(197,1100),(185,1172)])
inner_=curve([(276,1122),(290,1060),(301,1005),(311,962),(318,915),(326,872),(337,824)])
rim_in=curve([(284,824),(280,836),(264,893),(243,960),(222,1030),(206,1100),(192,1172)])
left=curve([(311,1132),(309,1090),(308,1040),(309,1000),(312,960)])
shade_r=curve([(360,1127),(352,1090),(346,1040),(342,990),(340,940),(338,890),(339,824)])
seamL=curve([(407,856),(401,872),(393,900),(388,935),(385,985),(383,1040),(381,1100),(379,1160)])
right=np.array([(430,1160),(430,836)],float)
br,dk,seamc=np.array([36,45,52.]),np.array([18,23,22.]),np.array([20,25,26.])
paint=np.zeros_like(B);al=np.zeros((Hh,W),np.float32)
def put(mask,c):
    global paint,al
    paint=paint*(1-mask[...,None])+c*mask[...,None];al=al+(1-al)*mask
put(poly(left,shade_r[-1:]*0+[[337,824]],np.array([[430,824],[430,1160],[311,1160]],float)),br)      # side of the bag
put(poly(left,(inner_[inner_[:,1]<964]-[5,0]),shade_r[::-1],np.array([[360,1160],[311,1160]],float)),dk)      # its shadow side
put(poly(seamL,(seamL-[7,0])[::-1]),seamc)
put(poly(outer,[[200,1176],[258,1176]],inner_),dk);put(poly(outer,rim_in[::-1]),np.array([37,46,53.]))
Rs=cv2.GaussianBlur(R.astype(np.float32),(0,0),1.2)[...,None]
bmf=bm.astype(np.float32);PT=paint/np.maximum(al,1e-3)[...,None]+GR*.8
B=B*(1-Rs)+PT*Rs;bmf=bmf*(1-Rs[...,0])+al*Rs[...,0]
B[t]=(np.array([38,48,56.])+GR)[t]
# zipper pull: rounded tip with its hole, ready for a small ring
pc=np.zeros((60*8,60*8),np.uint8);o_=np.array([360,820]);k_=lambda p:tuple(int(round(v*8)) for v in(np.array(p)-o_))
tip=pc.copy();cv2.line(tip,k_((398,828)),k_((386,847)),255,int(17*8));tip=cv2.resize(tip,(60,60),interpolation=cv2.INTER_AREA)/255.
ho=pc.copy();cv2.circle(ho,k_((385,848)),int(4.6*8),255,-1);ho=cv2.resize(ho,(60,60),interpolation=cv2.INTER_AREA)/255.
sl=(slice(820,880),slice(360,420));tp=tip*(Y[sl]>833);B[sl]=B[sl]*(1-tp[...,None])+(np.array([113,130,149.])+GR[sl]*.6)*tp[...,None];B[sl]=B[sl]*(1-ho[...,None])+np.array([20,26,27.])*ho[...,None];bmf[sl]=np.maximum(bmf[sl],tp)
# the approved picture's own fence right around the bag, for when it stands still
near=cv2.dilate((bmf>.5).astype(np.uint8),np.ones((15,15)));bad=cv2.dilate(((flag|arm)>0).astype(np.uint8),np.ones((13,13)));keep=((near==1)&(bad==0)&(Y<1000)).astype(np.float32);keep=cv2.GaussianBlur(keep,(0,0),1.5)[...,None]
bg2=bg*(1-keep)+af*keep
def rgba(img,m):return np.dstack([img,cv2.GaussianBlur(m.astype(np.float32),(0,0),.8)*255]).astype(np.float32)
BL=np.dstack([B,bmf*255]).astype(np.float32);np.savez('layers2.npz',bg2=bg2.clip(0,255),bg=bg.clip(0,255),bag=BL,flag=rgba(af,flag),arm=rgba(af,arm),dust=rgba(af,du),P=P)
al=BL[...,3:]/255;im=bg2*(1-al)+BL[...,:3]*al;im2=bg*(1-al)+BL[...,:3]*al
c=lambda x,z=2:cv2.resize(x[680:1500,40:540].clip(0,255).astype(np.uint8),(1000,1640),interpolation=cv2.INTER_CUBIC)
cv2.imwrite('z2.jpg',np.hstack([c(im),c(bg)]))
