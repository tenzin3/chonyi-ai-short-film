# Beyond the limit: present <-> childhood, slow, faster, score. Built only from clips we already have.
import cv2,numpy as np,glob,subprocess,os,ink7,paint,music
from ink7 import cam,ease,R,W,H,xx,yy
os.chdir('/tmp/p');rng=np.random.default_rng(4);rd=lambda d:[cv2.imread(x) for x in sorted(glob.glob(d+'/*.png'))]
g=np.array([.9956,1.0018,.9965]);B=[]
for q,x in enumerate(rd('w2')):
    x=np.clip(x*g,0,255).astype(np.uint8);B.append(np.clip(paint.fix(x,q),0,255).astype(np.uint8) if q>=57 else x)
def pale(im):
    f=im.astype(np.float32);h=cv2.cvtColor(im,cv2.COLOR_BGR2HSV).astype(np.float32)
    m=np.clip((h[...,2]-165)/45,0,1)*np.clip((92-h[...,1])/30,0,1);m=cv2.GaussianBlur(m,(0,0),1.5)[...,None]
    y=f.mean(2,keepdims=True);t=np.array([222.7,235.5,241.6],np.float32);t=y*t/t.mean()*1.02;return np.clip(f*(1-.68*m)+t*.68*m,0,255).astype(np.uint8)
I=[pale(x) for x in rd('dc')]
dis=cv2.DISOpticalFlow_create(1);FL={}
def between(X,k,x):                    # in-between drawings for the slow part
    a=int(np.floor(x));t=x-a
    if t<.02 or a+1>=len(X):return X[min(a,len(X)-1)]
    if (k,a) not in FL:
        p,q=[cv2.cvtColor(X[j],cv2.COLOR_BGR2GRAY) for j in (a,a+1)];FL[k,a]=(dis.calc(p,q,None),dis.calc(q,p,None))
    f,b=FL[k,a];w=lambda im,fl,s:cv2.remap(im,(xx+s*fl[...,0]).astype(np.float32),(yy+s*fl[...,1]).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    return np.clip(w(X[a],b,t)*(1-t)+w(X[a+1],f,1-t)*t,0,255).astype(np.uint8)
bi=lambda u:np.interp(u,[19,22,26,30,34,38,42,46,50],[59.5,60.5,63,72,79.5,86,91,112,120])-1
bold=lambda u:between(B,'b',bi(u));inkf=lambda u:between(I,'i',u-1)
def present(u):                        # after u=50 only the childhood clip goes on, so it is recoloured in today's flat colours
    if u<=50:return bold(u)
    im=cv2.bilateralFilter(inkf(u),7,45,7);f=im.astype(np.float32);h=cv2.cvtColor(im,cv2.COLOR_BGR2HSV).astype(np.float32);y=f.mean(2)/255
    s=np.clip((h[...,1]-62)/40,0,1)[...,None];y=np.clip((y-.08)/.80,0,1);y=(np.round(y*5)/5*.6+y*.4)[...,None]
    sky=np.float32([198,210,178])*(1-.30*(yy/H)[...,None]);return np.clip((np.float32([34,36,34])*(1-y)+sky*y)*(1-s)+f*1.03*s,0,255).astype(np.uint8)
KB=np.array([(22,46,68),(26,34,82),(30,25,105),(34,26,120),(38,32,130),(42,40,137),(46,52,142),(50,67,143),(53,82,144),(56,90,144),(59,108,138),(62,116,135),(65,131,120),(68,137,114),(71,139,91),(74,135,79),(77,126,58),(80,124,47)],float)
KF_=np.array([(22,65,88),(30,68,85),(42,67,82),(50,68,88),(59,82,92),(68,75,92),(77,72,119)],float);KS=np.array([(22,28,220),(42,45,215),(59,55,215),(68,45,232),(77,75,290)],float)
at=lambda K,u:(np.interp(u,K[:,0],K[:,1])*W/180,np.interp(u,K[:,0],K[:,2])*H/318)
def shot(im,p,z,q=(.5,.46),rot=0,sh=(0,0)):   # put point p of the picture at q of the screen, never showing an empty edge
    c,s=np.cos(rot),np.sin(rot);zz=z*(1+abs(rot)*1.6);tx=np.clip(q[0]*W-p[0]*zz,W-W*zz,0);ty=np.clip(q[1]*H-p[1]*zz,H-H*zz,0)
    M=np.array([[zz,0,tx],[0,zz,ty],[0,0,1]]);Q=np.array([[c,-s,W/2-c*W/2+s*H/2+sh[0]],[s,c,H/2-s*W/2-c*H/2+sh[1]],[0,0,1]])
    return cv2.warpAffine(im,(Q@M)[:2],(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
hb=cv2.imread(R+'part-4/2-the-double-clutch.png');hi=cv2.imread(R+'part-3/ink-2-double-clutch-fixed.png')
def still(im,cx,cy,w):                 # sharp close-up from the big pictures
    w_=w*1530;h_=w_*H/W;x=np.clip(cx*1530-w_/2,0,1530-w_);y=np.clip(cy*2720-h_/2,0,2720-h_);k=W/w_
    return cv2.warpAffine(im,np.float32([[k,0,-x*k],[0,k,-y*k]]),(W,H),flags=cv2.INTER_CUBIC)
LUM=np.float32([.0722,.7152,.2126])
lin=lambda f:np.where(f<=10,f/3295.,((f/255+.055)/1.055)**2.4).astype(np.float32);unl=lambda l:255*np.where(l<.0031,l*12.92,1.055*np.maximum(l,1e-6)**(1/2.4)-.055)
def even(im,a=1.):                     # same light in both worlds, so fast changes don't flash
    l=lin(im.astype(np.float32));s=cv2.resize(l@LUM,(60,106),interpolation=cv2.INTER_AREA)
    m=cv2.resize(cv2.GaussianBlur(s,(0,0),5,borderType=cv2.BORDER_REFLECT),(W,H));k=(np.clip(.33/np.maximum(m,.03),.45,1.9)**a)[...,None]
    return np.clip(unl(np.clip(l*k,0,1)),0,255).astype(np.uint8)
def splat(seed,cx,cy,r):
    q=np.random.default_rng(seed);d=np.hypot(xx-cx,yy-cy)+1e-3;an=np.arctan2(yy-cy,xx-cx);e=np.zeros_like(d)
    for k in range(3,17):e+=np.cos(k*an+q.random()*6.3)*q.normal()/np.sqrt(k)
    m=np.ascontiguousarray((d<r*(1+.35*e)).astype(np.float32))
    for _ in range(26):
        a=q.random()*6.3;l=r*(1.1+q.random()*1.8);c=(int(cx+np.cos(a)*l),int(cy+np.sin(a)*l));s=int(max(1,q.exponential(r*.09)));cv2.ellipse(m,c,(int(s*2.2)+1,s),float(np.degrees(a)),0,360,1,-1,cv2.LINE_AA)
    return cv2.GaussianBlur(m,(0,0),.9)[...,None]
SP=[splat(k,*[(15,60,80),(465,800,95),(470,70,70),(10,800,90),(478,640,60),(4,560,60)][k%6]) for k in range(12)]
def streaks(im,ang,n):
    K=np.zeros((n,n),np.float32);c=n//2;cv2.line(K,(int(c-np.cos(ang)*c),int(c-np.sin(ang)*c)),(int(c+np.cos(ang)*c),int(c+np.sin(ang)*c)),1,1);return cv2.filter2D(im,-1,K/K.sum(),borderType=cv2.BORDER_REFLECT)
BLK=np.float32([34,30,30]);ORG=np.float32([28,98,232])
def hit(im,k,seed,kd,amp,sp=True,st=True):
    if k==0 and st:im=streaks(im,rng.random()*3.14,int(9+22*amp))
    if False:m=SP[seed%12]*[.95,.8,.45][k];im=im*(1-m)+(ORG if kd=='i' else BLK)*m
    return np.clip(im,0,255).astype(np.uint8)
def frame(kd,u,kind,z,k,n,seed,amp,run=None):
    run=seed if run is None else run;e=np.exp(-k/1.8)*(.45 if n==1 else 1);sh=(16*amp*e*np.cos(k*2.7+seed),14*amp*e*np.sin(k*2.3+seed));mv=lambda im:cv2.warpAffine(im,np.float32([[1,0,sh[0]],[0,1,sh[1]]]),(W,H),borderMode=cv2.BORDER_REFLECT)
    if kind=='eyes':return mv(cam(still(hi,.398,.430,.20) if kd=='i' else still(hb,.440,.262,.27),1.04+.1*e,.5,.5))
    if kind=='hand':return mv(cam(still(hi,.405,.590,.31) if kd=='i' else still(hb,.297,.450,.50),1.04+.1*e,.5,.5))
    im=inkf(round(u)) if kd=='i' else (B[int(round(float(bi(u))))] if u<=50 else present(max(51,round(u))));z=z*(1+.16*amp*e)+.05*k/n;r=(.05 if run%2 else -.045)*amp*(.35+.65*e)*(1 if z>1.2 else 0)
    p={'ball':at(KB,u),'face':at(KF_,u),'feet':at(KS,u),'wide':(W*.5,H*.46)}[kind];o=shot(im,p,z,(.5,.45),r,sh);return cv2.addWeighted(o,1.45,cv2.GaussianBlur(o,(0,0),1.3),-.45,0)
V=[];off=2196;lead=48                  # the film just before it
os.makedirs('ld',exist_ok=True);[os.remove(x) for x in glob.glob('ld/*.png')]
subprocess.run(['ffmpeg','-v','error','-y','-i','film15.mp4','-vf',f"select='between(n,{off+170-lead},{off+169})'",'-fps_mode','passthrough','ld/%03d.png'],check=True);V+=rd('ld');assert len(V)==lead
# ROUND ONE
P1=[('i','wide',1.08,6),('b','ball',1.4,6),('i','face',1.5,6),('b','feet',1.4,6),('i','ball',1.35,6),('b','face',1.5,6),('i','eyes',1,3),('b','eyes',1,3),('i','ball',1.5,3),('b','ball',1.5,3)]
c1=[];tot=sum(p[3] for p in P1);c=0
for s,(kd,kind,z,n) in enumerate(P1):
    c1.append(len(V))
    for k in range(n):
        im=even(frame(kd,22+14*c/tot,kind,z,k,n,s,.8),1. if s>=5 else .35);V.append(hit(im,k,s,kd,.8,s!=1));c+=1
# THE WORLD STOPS: both lives in one picture, the border runs through the ball
sl=len(V);n=96;N1=ink7.noise((90,1),(22,.45),(7,.12));fk=np.random.default_rng(9);FK=[(fk.random()*W,fk.random()*H,2+fk.exponential(4),fk.random()*6.3,fk.random()<.5) for _ in range(46)]
for k in range(n):
    t=k/(n-1);u=36+7*(1-(1-t)**1.7)*.93+.4*t;a,b=inkf(u).astype(np.float32),bold(u).astype(np.float32);x,y=at(KB,u);th=1.15+.75*np.sin(t*2.4-.9)
    d=(xx-x-22)*np.cos(th)-(yy-y)*np.sin(th)*.55+16*N1+10*np.sin(yy/46+k*.06);m=np.clip(d/3+.5,0,1)[...,None]
    e=np.exp(-(d/5.5)**2)[...,None]*np.clip(.55+.45*ink7.N3,0,1)[...,None];o=a*(1-m)+b*m;o=np.ascontiguousarray((o*(1-.9*e)+BLK*.9*e).astype(np.float32))
    for (fx,fy,fs,fa,or_) in FK:
        q=((fx+10*np.sin(fa+k*.05))%W,(fy-k*(.35+fs*.07))%H);cv2.ellipse(o,(int(q[0]*8),int(q[1]*8)),(int(fs*8),int(fs*3.4)),float(np.degrees(fa)+k*1.6),0,360,(28,98,232) if or_ else (34,30,30),-1,cv2.LINE_AA,3)
    z=1.06+.44*ease(t)+.10*np.exp(-k/2.);im=shot(np.clip(o,0,255).astype(np.uint8),(x*.45+W*.275,y*.6+H*.12),z,(.46,.45),.035*np.sin(t*3-.6))
    V.append(hit(im,k,0,'i',.9,False) if k<1 else im)
# ROUND TWO
L2=[4]*3+[3]*4+[2]*12+[1]*12;KN=['wide']*2+['ball']*3+['eyes']*6+['ball']*8;RN=np.cumsum([0]+[KN[q]!=KN[q-1] for q in range(1,19)]).tolist();tot=sum(L2);c=0;c2=[]
for s,n in enumerate(L2):
    c2.append(len(V));kd='bi'[s%2];kind=KN[s] if s<19 else 'ball'
    for k in range(n):
        t=c/(tot-1);u=43.3+36.7*(.55*t+.45*t**2.2);z={'wide':1.1,'ball':1.42,'face':1.5}.get(kind,1.);run=RN[min(s,18)];new=s==0 or(s<19 and RN[s]!=RN[s-1])
        im=frame(kd,u,kind,z,k,n,s,1.15,run)
        if n==1:                       # both worlds at once, torn into strips
            ot=frame('i' if kd=='b' else 'b',u,'ball',z,k,n,s,1.15,run);an=.9+(s-19)*.42;d=(xx-W*.5)*np.cos(an)+(yy-H*.45)*np.sin(an)+9*N1;m=np.clip(d/2+.5,0,1)[...,None];ln=np.exp(-(d/4.)**2)[...,None]*.85;im=even(ot)*(1-m)+even(im)*m;im=np.clip(im*(1-ln)+BLK*ln,0,255).astype(np.uint8)
        else:im=even(im)
        V.append(hit(im,k,s+3,kd,1.1,s%3==0 or n>2,new));c+=1
# he lets go: silence
sil=len(V);n=36
for k in range(n):
    t=k/(n-1);u=80+16.5*t**1.08;q=ease(min(1,t*1.15));V.append(cam(inkf(u),1+.75*q,.5+.06*q,.5-.24*q))
drop=len(V);z=1.75;w_,h_=W/z,H/z;x_=np.clip(.56*W-w_/2,0,W-w_);y_=np.clip(.26*H-h_/2,0,H-h_)
bu=ink7.burst([cam(I[q],1.75,.56,.26) for q in (97,98,99,100)],21,((262-x_)*z,(262-y_)*z))+[ink7.pres(21+i) for i in range(39)]
for k,im in enumerate(bu):
    e=np.exp(-k/5.);V.append(cv2.warpAffine(cam(im,1.04+.22*e+.0006*k,.5,.45),np.float32([[1,0,20*e*np.cos(k*2.4)],[0,1,24*e*np.sin(k*2.1+1)]]),(W,H),borderMode=cv2.BORDER_REFLECT))
print('frames',len(V),'r1',c1,'slow',sl,'r2',c2,'silence',sil,'drop',drop)
# fast parts: light may only drift, never jump, area by area (drawing, colour and movement stay)
def calm(i0,i1,lim=.07,tau=14.):
    ref=None;sm=lambda l:cv2.resize(l@LUM,(30,53),interpolation=cv2.INTER_AREA)
    for k in range(i0,i1):
        l=lin(V[k].astype(np.float32));c=sm(l)
        if ref is None:ref=c.copy()
        ref=ref+(np.clip(c,.1,.45)-ref)/tau;t=ref+np.clip(c-ref,-lim,lim)
        for _ in range(1):
            c=sm(l);l=np.clip(l*cv2.resize(np.clip(t/np.maximum(c,.012),.6,1.45),(W,H),interpolation=cv2.INTER_LINEAR)[...,None],0,1)
        V[k]=np.clip(unl(l),0,255).astype(np.uint8)
calm(c1[4],sl);calm(c2[0],sil,.052)
S=music.make(len(V),c1,sl,c2,sil,drop)
aud=lambda f:np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-ac','2','-ar','48000','-f','f32le','-'],capture_output=True,check=True).stdout,np.float32).reshape(-1,2).copy()
fa=aud('film15.mp4')[(off+170-lead)*2000:(off+170)*2000];fa[-3000:]*=np.linspace(1,0,3000)[:,None];S[:len(fa)]+=fa
sw=aud(R+'part-3/raw-6-double-clutch.mp4')[91*2000:103*2000];sw[:2000]*=np.linspace(0,1,2000)[:,None];sw[-6000:]*=np.linspace(1,0,6000)[:,None];q=(drop-4)*2000;S[q:q+len(sw)]+=sw*.55
S*=.84/np.abs(S).max();S=S.astype(np.float32);S.tofile('lim.f32')
p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','24','-i','-','-f','f32le','-ar','48000','-ac','2','-i','lim.f32','-c:v','libx264','-crf','14','-preset','slow','-pix_fmt','yuv420p','-colorspace','smpte170m','-color_primaries','bt709','-color_trc','bt709','-c:a','aac','-b:a','192k','-movflags','+faststart','-shortest','lim.mp4'],stdin=subprocess.PIPE)
for v in V:p.stdin.write(v.tobytes())
p.stdin.close();assert p.wait()==0
# flash check, close to WCAG: opposing changes of 10% relative luminance, darker side under .8, within any second
Y=np.stack([cv2.resize(lin(v.astype(np.float32))@LUM,(30,53),interpolation=cv2.INTER_AREA) for v in V]);np.save('Y.npy',Y)
ref=Y[0].copy();dr=np.zeros_like(ref);ev=np.zeros(Y.shape,bool)
for k in range(1,len(Y)):
    d=Y[k]-ref;up=(d>=.1)&(ref<.8);dn=(d<=-.1)&(Y[k]<.8);ev[k]=(up&(dr<=0))|(dn&(dr>=0));ref=np.where(up|dn|((dr>0)&(d>0))|((dr<0)&(d<0)),Y[k],ref);dr=np.where(up,1,np.where(dn,-1,dr))
w=np.array([ev[max(0,k-23):k+1].sum(0) for k in range(len(Y))]);bad=(w>6).mean((1,2));print('worst share of picture over 3 flashes/s: %.2f at frame %d'%(bad.max(),bad.argmax()))
big=ev.mean((1,2))>.25;cb=[int(big[max(0,k-23):k+1].sum()) for k in range(len(Y))];print('large-area changes in one second, worst',max(cb),'at',int(np.argmax(cb)),'(6 = 3 flashes)')
ix=[q+2 for q in c1]+list(range(sl,c2[0],9))+list(range(c2[0],sil))+list(range(sil,drop,6))+list(range(drop,len(V),5))
s=[cv2.putText(cv2.resize(V[i],(150,265)),str(i),(3,18),0,.55,(0,0,255),2) for i in ix]
while len(s)%13:s.append(s[0]*0)
cv2.imwrite('q9.jpg',np.vstack([np.hstack(s[k:k+13]) for k in range(0,len(s),13)]))
