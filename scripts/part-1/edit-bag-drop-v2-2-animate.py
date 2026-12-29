# Bag drop, version 2: small keychain, gentle zoom, then the camera swings right to the players. 24 fps, no generation.
import cv2,numpy as np
from scipy.interpolate import PchipInterpolator as PC
L=np.load('layers.npz');L2=np.load('layers2.npz');flag,arm,dust,P=[L[k] for k in('flag','arm','dust','P')];bg,bg2,bag=[L2[k] for k in('bg','bg2','bag')]
W,H=1080,1920;OW,OH=960,1696;K=OW/1080                # drawn at twice the film size
FS=.40                                                # keychain size compared with version 1
def pm(l):q=l.copy();q[...,:3]*=q[...,3:]/255;return q
def rot(c,deg,sx=1,sy=1,dx=0,dy=0):
    t=np.deg2rad(deg);A=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])@np.diag([sx,sy]);c=np.array(c,float);return np.vstack([np.hstack([A,(c-A@c+[dx,dy])[:,None]]),[0,0,1]])
ss=cv2.GaussianBlur;half=ss(pm(flag),(0,0),.7)
bagP,armP,dustP=pm(bag),pm(arm),pm(dust)
def wp(l,M,b=cv2.BORDER_CONSTANT):return cv2.warpAffine(l,M[:2].astype(np.float32),(OW,OH),flags=cv2.INTER_LINEAR,borderMode=b)
def ov(b,q):return b*(1-q[...,3:]/255)+q[...,:3]
sm=lambda a,b,x:(lambda u:u*u*(3-2*u))(np.clip((x-a)/(b-a),0,1))
REL,LAND=9.,16.;UP=430.;BASE=(520,1500)
sh=np.zeros((H,W),np.float32);cv2.ellipse(sh,(470,1470),(400,52),2,0,360,1,-1);sh=ss(sh,(0,0),5)
def flagang(t):
    a0=8*np.sin(REL*.8)
    if t<REL:return 8*np.sin(t*.8)
    if t<LAND:return a0+(t-REL)/(LAND-REL)*32
    u=(t-LAND)/24;return (a0+32)*np.exp(-1.7*u)*np.cos(2*np.pi*1.9*u)
def scene(t,V):                                       # V: picture -> drawn frame
    f=np.clip((t-REL)/(LAND-REL),0,1);y=-UP*(1-f*f);k=max(t-LAND,0);r=float(sm(LAND+6,LAND+14,t))
    b=bg if r==0 else bg2 if r==1 else bg*(1-r)+bg2*r
    im=wp(b,V,cv2.BORDER_REPLICATE);im*=1-(.30*(.25+.75*f**2))*wp(sh,V)[...,None]
    sq=.075*np.exp(-k/2.2)*np.cos(k*.9) if t>=LAND else -.015*f;tilt=-3.2*np.exp(-k/5)*np.cos(k*.55) if t>=LAND else -3.2*f
    M=V@rot(BASE,tilt,1+sq*.6,1-sq,0,y);bq=wp(bagP,M);im=ov(im,bq)
    F=M@rot(P,flagang(t),FS,FS);fq=wp(half if V[0,0]*FS<.8 else pm(flag),F)
    D=np.eye(3);D[:2,2]=np.array([5,7])*V[0,0];sd=ss(wp(half,D@F)[...,3],(0,0),2.5*V[0,0]);im*=1-(.45*sd/255*bq[...,3]/255)[...,None]
    im=ov(im,fq)
    if t>=LAND:
        u=k/24;g=.35+.75*(1-np.exp(-u*7));al=np.clip(1.15-u*.62,0,1)*min(1,.4+k*.3)
        if al>0:im=ov(im,wp(dustP,V@rot((470,1500),0,g+.10*u,g+.05*u,0,-26*u))*al)
    h=-(UP-62)*(1-sm(REL+1,LAND+5,t))+10*np.sin(max(t-LAND-5,0)*.09)*np.exp(-max(t-LAND-5,0)/40)
    return ov(im,wp(armP,V@rot((760,-60),1.6*np.sin(max(t-LAND,0)*.13)*np.exp(-max(t-LAND,0)/30),1,1,0,h)))
sure=cv2.resize(cv2.imread('sure-end.png'),(OW,OH),interpolation=cv2.INTER_AREA).astype(np.float32);GAP=460;TOP=OH+GAP;PAN1=13.
def camy(t):u=np.clip(t/PAN1,0,1);return TOP*u**2.2/(u**2.2+(1-u)**1.7)
def VV(z,c):return np.array([[z*K,0,OW/2-z*K*c[0]],[0,z*K,OH/2-z*K*c[1]],[0,0,1]])
ZE=2.15;SW,LEN=60,40;END=SW+LEN                         # the swing to the right starts at SW
REST=(np.array([318.5,923.]));REST=P+(np.array([218.5,968.])-P)*FS   # middle of the small flag
def zoomat(t):
    e=float(sm(LAND+3,SW-3,t));z=np.exp(np.log(ZE)*e)*(1+.012*max(t-SW+12,0)/12);tc=REST+[38,30]
    w=(1-1/z)/(1-1/ZE) if z<ZE else 1.;c=np.array([540,954.])*(1-w)+tc*w;return z,c
def lim(z,c):h=np.array([540,954.])/z;return np.clip(c,h,np.array([W,H])-h)
def out(im):return cv2.resize(im,(480,848),interpolation=cv2.INTER_AREA)
def frame(i):
    N=31 if i<PAN1+1 else 13 if i<LAND+8 else 7;acc=0
    for j in range(N):
        t=max(i+(j/N-.5)*.6,0)
        if t<PAN1:
            y=camy(t);V=VV(1,(540,954));sc=scene(t,V);a=sure[-60:].mean(0);b=sc[:60].mean(0);w=np.linspace(0,1,GAP)[:,None,None];w=w*w*(3-2*w)
            st=np.vstack([sure,a*(1-w)+b*w,sc]);y0=min(y,len(st)-OH);im=st[int(y0):int(y0)+OH]
        else:
            z,c=zoomat(t);k=t-LAND;s_=(np.array([4,17])*np.exp(-k/2.4)*np.cos(k*2.1)) if k>=0 else 0;im=scene(t,VV(z,lim(z,c+s_)))
        acc=acc+im
    return out(acc/N)
# --- the swing: both pictures share one world, measured in picking teams pixels
TK=1530/1080;teams=np.load('teamsC.npy');bt=np.load('bt.npy');R=bt[2]/910;BC=np.array([500.,1055.])
z0,c0=zoomat(SW);c0=lim(z0,c0);w0=(c0-BC)*R+bt[:2];Z0=z0/R
U=[0,.18,.42,.70,1];lz=PC(U,np.log([Z0,Z0*.62,5.2,1.75,1]))
cx=PC(U,[w0[0],w0[0]+9,250,610,540]);cy=PC(U,[w0[1],w0[1]+1,935,900,954])
def ease(u):u=1-(1-u)**1.25;return u*u*u*(10+u*(6*u-15))
def swing(i):
    acc=0;N=25
    for j in range(N):
        u=np.clip((i+1+(j/N-.5)*.7)/LEN,0,1);u=float(ease(u));Z=float(np.exp(lz(u)));c=np.array([float(cx(u)),float(cy(u))]);h=np.array([540,954.])/Z;c=np.maximum(c,h);c=np.minimum(c,np.array([1080,1908])-h)
        w=float(sm(2.45,1.75,np.log(Z)));im=0
        if w<1:im=(1-w)*scene(SW+i+1,VV(Z*R,(c-bt[:2])/R+BC))
        if w>0:
            V=VV(Z,c)@np.diag([1/TK,1/TK,1]);im=im+w*wp(teams,V,cv2.BORDER_REPLICATE)
        acc=acc+im
    return out(acc/N)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(4) as ex:F=list(ex.map(frame,range(1,SW+1)))+list(ex.map(swing,range(LEN-1)))
    F=np.array(F).clip(0,255).round().astype(np.uint8);np.save('bagF2.npy',F);print(len(F))
    s=F[[4,8,11,14,16,18,22,27,33,40,48,56,59]+list(range(60,len(F)-6,2))+list(range(len(F)-6,len(F),2))];n=8;s=[cv2.resize(x,(225,398),interpolation=cv2.INTER_AREA) for x in s];s+=[s[-1]*0]*(-len(s)%n);cv2.imwrite('bs2.jpg',np.vstack([np.hstack(s[i:i+n]) for i in range(0,len(s),n)]))
