# Closed eyes melt into ink, then the three scores with camera moves. Joined to the film without re-encoding it.
MUTE=False
import cv2,numpy as np,glob,subprocess,os
R='film-files/';FILM=R+'film-so-far-55s-part-3-edited.mp4';W,H,SR=480,848,48000
os.chdir('/tmp/p');os.system(f'ffmpeg -v error -y -sseof -0.5 -i {FILM} -update 1 fe.png')
L=cv2.imread('fe.png').astype(np.float32);C=[cv2.imread(x) for x in sorted(glob.glob('m1u/*.png'))]
rng=np.random.default_rng(7);paper=C[104].astype(np.float32);M=C
Z2=[cv2.imread(x) for x in sorted(glob.glob('z2/*.png'))];gz=np.float32([222.7,235.5,241.6])/Z2[64].reshape(-1,3).astype(np.float32).mean(0);print('gain new scores',gz)
Z2=[np.clip(x*gz,0,255).astype(np.uint8) for x in Z2];C=Z2
def noise(*sc):
    o=np.zeros((H,W),np.float32)
    for s,w in sc:
        n=cv2.resize(rng.normal(size=(int(H/s)+3,int(W/s)+3)).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC);o+=w*n/n.std()
    return o/o.std()
def cam(im,z,px,py):
    w,h=W/z,H/z;x=np.clip(px*W-w/2,0,W-w);y=np.clip(py*H-h/2,0,H-h)
    return cv2.warpAffine(im,np.float32([[z,0,-x*z],[0,z,-y*z]]),(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
ease=lambda t:(lambda t:t*t*(3-2*t))(np.clip(t,0,1))
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
# his portrait as an ink wash on the paper
g=cv2.bilateralFilter(cv2.cvtColor(L.astype(np.uint8),cv2.COLOR_BGR2GRAY),9,40,9).astype(np.float32)
wash=np.clip((g-25)/150,0,1)**.8;wash=np.clip(wash+.07*noise((90,1),(22,.6),(5,.3)),0,1)
ink=np.array([42,44,46],np.float32);port=ink+(paper-ink)*wash[...,None]
hs=cv2.cvtColor(L.astype(np.uint8),cv2.COLOR_BGR2HSV);sat=cv2.GaussianBlur(((hs[...,1]>120)&(hs[...,2]>60)&((hs[...,0]<16)|(hs[...,0]>170))).astype(np.float32),(0,0),2)[...,None]
port=port*(1-.55*sat)+(L*.75+paper*.25)*.55*sat;port*=paper/paper.mean((0,1))
d=np.hypot((xx-440)/W*.8,(yy-20)/H*1.25);d=d/d.max()
F1=d+.10*noise((130,1),(48,.38),(16,.07));F2=np.hypot((xx-320)/W,(yy-740)/H*1.2);F2=F2/F2.max()+.12*noise((130,1),(48,.38),(16,.07))
drip=np.clip(cv2.resize(rng.random((1,16)).astype(np.float32),(W,1),interpolation=cv2.INTER_CUBIC),0,1)**3
def layer(a,b,f,p,edge=1.):
    # b grows into a behind a wet, dark rim
    r=f.min()-.05+(f.max()-f.min()+.25)*p;m=np.clip((r-f)/.045,0,1)[...,None]
    e=np.exp(-((r-f-.01)/.035)**2)*edge+.35*edge*np.exp(-((r-f-.09)/.07)**2);e=np.clip(e*(.75+.25*N3),0,1)[...,None]
    o=a*(1-m)+b*m;return o*(1-.86*e)+ink*.86*e
N3=noise((14,1),(4,.5));V=[];T1=62
for i in range(T1):
    q=i//2*2                                    # on twos, like the paintings
    k=ease((q-6)/40);sh=(k*46*drip*np.ones_like(yy)*(yy/H)).astype(np.float32)
    A=cv2.remap(L,xx,yy-sh,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    B=cv2.remap(port,xx,yy-sh*.8,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    a=layer(A,B,F1,np.clip((q-1)/32,0,1),.9 if q<34 else 0) if q>0 else A
    src=C[0] if i<50 else C[(i-50)//2]
    o=layer(a,src.astype(np.float32),F2,np.clip((q-27)/31,0,1),1.) if q>27 else a
    V.append(cam(np.clip(o,0,255).astype(np.uint8),1+.0009*i,.5,.55))
nT=len(V);s0=(T1-50)//2;z0=1+.0009*T1
MAP=[]
def seg(a,b,f,sp=1.):
    n=max(2,round((b-a)/sp));MAP.append((a,b,n))
    for i in range(n):V.append(f(C[min(b-1,int(a+(i+.5)*(b-a)/n))],i/(n-1)))
def sg(X,k,a,b,f,sp=1.):
    n=max(2,round((b-a)/sp));MAP.append((k,a,b,n))
    for i in range(n):V.append(f(X[min(b-1,int(a+(i+.5)*(b-a)/n))],i/(n-1)))
# first score (new clip, friend in the uniform), second score (kept), third score (new clip)
sg(Z2,11,s0,63,lambda im,t:cam(im,z0+(1.30-z0)*ease(t*2.2)*(1-ease((t-.42)*3)),.5+.06*ease(t*2),.56),1.12)
sg(M,3,56,104,lambda im,t:cam(im,1+.42*ease(t*1.3)-.42*ease((t-.86)*7),.5,.62-.17*ease((t-.3)*2)),1.15)
sg(Z2,11,66,111,lambda im,t:cam(im,1.34-.34*ease((t-.38)*2),.66-.16*ease((t-.35)*2),.80-.30*ease((t-.35)*2.2)),1.28)
def hit(im,t):
    k=(1-t)**2;return cam(im,1.05+.06*k,.5+.014*k*rng.uniform(-1,1),.45+.014*k*rng.uniform(-1,1))
sg(Z2,11,111,121,hit)
last=V[-1].astype(np.float32);F3=np.hypot((xx-270)/W,(yy-290)/H);F3=F3/F3.max()+.12*noise((130,1),(48,.38),(16,.07))
for i in range(16):V.append(np.clip(layer(last,paper,F3,(i//2*2+2)/16,.9 if i<12 else 0),0,255).astype(np.uint8))
nM=len(V)
R4=[cv2.imread(x) for x in sorted(glob.glob('n2/*.png'))]
def grade(im):
    # same warm paper as the film, and dark ink wood like the hoop in the scores
    f=im.astype(np.float32)*np.array([222.7/228,235.5/234.8,241.6/237.7],np.float32)
    h=cv2.cvtColor(np.clip(f,0,255).astype(np.uint8),cv2.COLOR_BGR2HSV).astype(np.float32)
    m=np.clip((h[...,0]-14)/3,0,1)*np.clip((50-h[...,0])/6,0,1)*np.clip((h[...,1]-34)/24,0,1);m=cv2.GaussianBlur(m,(0,0),1)[...,None]
    g=cv2.cvtColor(np.clip(f,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY)[...,None].astype(np.float32)*np.array([.80,.86,.90],np.float32)*.86
    return np.clip(f*(1-.78*m)+g*.78*m,0,255).astype(np.uint8)
import rims
R5=[rims.red(i,grade(x)) for i,x in enumerate(rims.F)]
MAP4=[]
def seg4(X,k,a,b,f,sp=1.):
    n=max(2,round((b-a)/sp));MAP4.append((k,a,b,n))
    for i in range(n):V.append(f(X[min(b-1,int(a+(i+.5)*(b-a)/n))],i/(n-1)))
seg4(R5,5,2,22,lambda im,t:cam(im,1.03+.09*t,.42,.44))
seg4(R5,5,24,63,lambda im,t:cam(im,1.02+.08*ease(t),.6,.42),1.25)
seg4(R5,5,67,87,lambda im,t:cam(im,1.03+.12*t,.45,.5),1.15)
gn=np.float32([222.7,235.5,241.6])/np.float32([229.7,239.2,243.5]);R4=[np.clip(x*gn,0,255).astype(np.uint8) for x in R4]
seg4(R4,4,0,61,lambda im,t:cam(im,1.0+.02*t,.5,.45))
nD=len(V)
def pale(im):
    # take the yellow out of the paper and ground, keep skin, ball and clothes
    f=im.astype(np.float32);h=cv2.cvtColor(im,cv2.COLOR_BGR2HSV).astype(np.float32)
    m=np.clip((h[...,2]-165)/45,0,1)*np.clip((92-h[...,1])/30,0,1);m=cv2.GaussianBlur(m,(0,0),1.5)[...,None]
    y=f.mean(2,keepdims=True);t=np.array([222.7,235.5,241.6],np.float32);t=y*t/t.mean()*1.02
    return np.clip(f*(1-.68*m)+t*.68*m,0,255).astype(np.uint8)
T=[pale(cv2.imread(x)) for x in sorted(glob.glob('t1/*.png'))];Q=[cv2.imread(x) for x in sorted(glob.glob('s2/*.png'))]
same=lambda im,t:im
seg4(T,6,2,24,same,1.15)
seg4(T,6,24,66,lambda im,t:cam(im,1+.10*np.sin(np.pi*t),.42,.5),.72)   # the floating part, slower but always moving
seg4(T,6,66,102,same)
g=24;last2=V[-1].astype(np.float32);F4=np.hypot((xx-290)/W,(yy-330)/H);F4=F4/F4.max()+.12*noise((130,1),(48,.38),(16,.07))
for i in range(g):V.append(np.clip(layer(last2,Q[0].astype(np.float32),F4,np.clip((i//2*2+1)/(g-3),0,1),.9),0,255).astype(np.uint8))
MAP4.append((0,0,0,g))
wr=lambda im,z:cam(im,z,.47,.62)
seg4(Q,7,0,92,same)
seg4(Q,7,92,121,lambda im,t:wr(im,1+.9*ease(t)),.5)
import malau as mala
U=[cv2.imread(x) for x in sorted(glob.glob('u8/*.png'))];X=[cv2.imread(x) for x in sorted(glob.glob('v1/*.png'))]
def gain(a,b):return np.clip((a.reshape(-1,3).astype(np.float32).mean(0)+1)/(b.reshape(-1,3).astype(np.float32).mean(0)+1),.9,1.1)
gU=gain(L[:250],U[0][:250]);U=[np.clip(f*gU,0,255).astype(np.uint8) for f in U];print('gain present',gU)
nE=len(V);E=mala.build(V[-1],paper.astype(np.uint8));gP=gain(U[0],E[-1]);print('gain picture',gP)
for i in range(len(E)):
    if i>=44:
        k=ease((i-60)/30);E[i]=np.clip(E[i]*(1-k)+cv2.multiply(E[i].astype(np.float32),np.float32(np.append(gP,1)))*k,0,255).astype(np.uint8)
V+=E;MAP4.append((-1,0,0,len(E)))
seg4(U,8,0,92,same)
nP=len(V)
seg4(X,9,4,37,same)
seg4(X,9,37,46,same,.62)          # the ball behind his back, a little slower so it reads
seg4(X,9,46,73,same,1.1)
print('frames',len(V),'transition',nT)
# sound
def aud(f,af='anull'):return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-af',af,'-ac','2','-ar',str(SR),'-f','f32le','-'],capture_output=True,check=True).stdout,np.float32).reshape(-1,2).copy()
nf=1316*2000;f=aud(FILM);f=np.pad(f,((0,max(0,nf-len(f))),(0,0)))[:nf];n=len(V)*2000;S=np.zeros((n,2),np.float32)
RW={3:aud(R+'part-3/raw-3-three-scores.mp4','lowpass=f=4200,aecho=0.9:0.5:70|150:0.22|0.12,volume=1.15'),11:aud(R+'part-3/raw-11-scoring-uniform.mp4','lowpass=f=4200,aecho=0.9:0.5:70|150:0.22|0.12,volume=1.15')};print('loud',{k:float(np.sqrt((v**2).mean())) for k,v in RW.items()})
q=T1*2000
for k_,a,b,m in MAP:
    x=RW[k_][a*2000:b*2000];t=(b-a)/m
    if abs(t-1)>.01:x=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-f','f32le','-ar',str(SR),'-ac','2','-i','-','-af',f'atempo={t:.4f}','-f','f32le','-'],input=x.tobytes(),capture_output=True).stdout,np.float32).reshape(-1,2)
    x=x[:m*2000].copy();k=600;x[:k]*=np.linspace(0,1,k)[:,None];x[-k:]*=np.linspace(1,0,k)[:,None];S[q:q+len(x)]+=x;q+=m*2000
print('segments',MAP)
def wash_snd(at,dur,g):
    m=int(dur*SR);x=rng.normal(size=(m,2)).astype(np.float32);x=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-f','f32le','-ar',str(SR),'-ac','2','-i','-','-af','lowpass=f=900,highpass=f=120,lowpass=f=1200','-f','f32le','-'],input=x.tobytes(),capture_output=True).stdout,np.float32).reshape(-1,2)[:m]
    t=np.linspace(0,1,len(x));x=x/np.abs(x).max()*(np.sin(np.pi*t**.7)**2)[:,None]*g;q=int(at*SR);e=min(len(x),n-q);S[q:q+e]+=x[:e]
E4='lowpass=f=5200,aecho=0.9:0.5:70|150:0.2|0.1';SN={4:aud(R+'part-3/raw-9-shout-uniform.mp4',E4),5:aud(R+'part-3/raw-5-bank-shots.mp4',E4),6:aud(R+'part-3/raw-6-double-clutch.mp4',E4),7:aud(R+'part-3/raw-10-mala-uniform.mp4','lowpass=f=6500,aecho=0.9:0.4:60|120:0.12|0.06'),8:aud(R+'part-3/raw-8-back-to-the-present.mp4'),9:aud(R+'part-4/raw-1-new-move.mp4')};q=nM*2000
for K,a,b,m in MAP4:
    if K==-1:
        t0=(q/2000)/24
        w0=len(S);wash_snd(t0,1.25,.22)
        a0=int(t0*SR)
        def boom(at,f0,dec,g):
            tt=np.arange(int(dec*4*SR))/SR;y=np.sin(2*np.pi*(f0*tt-f0*.35*tt**2/(dec*4)))*np.exp(-tt/dec)*np.minimum(1,tt/.004)*g;p0=int(at*SR);e=min(len(y),len(S)-p0);S[p0:p0+e]+=y[:e,None].astype(np.float32)
        boom(t0+34/24,58,.10,.42);boom(t0+38.5/24,50,.12,.32)      # one heartbeat on the empty paper
        boom(t0+44/24,72,.28,.62);wash_snd(t0+43.5/24,1.5,.34)      # color bursts out
        q+=m*2000;continue
    if not K:wash_snd((q/2000)/24-.15,1.1,.10);q+=m*2000;continue
    x=SN[K][a*2000:b*2000];t=(b-a)/m
    if K==4 and MUTE:x=x*0
    if abs(t-1)>.01:x=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-f','f32le','-ar',str(SR),'-ac','2','-i','-','-af',f'atempo={t:.4f}','-f','f32le','-'],input=x.tobytes(),capture_output=True).stdout,np.float32).reshape(-1,2)
    x=x[:m*2000].copy();k=600;x[:k]*=np.linspace(0,1,k)[:,None];x[-k:]*=np.linspace(1,0,k)[:,None];S[q:q+len(x)]+=x;q+=m*2000
print('rim segments',MAP4)
wash_snd(0,2.7,.13);wash_snd((nM-22)/24,.9,.10)
snd=np.clip(np.concatenate([f,S]),-.98,.98);snd.astype(np.float32).tofile('sv.f32');print('peak',np.abs(snd).max())
p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','24','-i','-','-c:v','libx264','-crf','14','-preset','slow','-pix_fmt','yuv420p','-colorspace','smpte170m','-color_primaries','bt709','-color_trc','bt709','segv0.mp4'],stdin=subprocess.PIPE)
for v in V:p.stdin.write(v.tobytes())
p.stdin.close();p.wait()
subprocess.run(f'ffmpeg -v error -y -i {FILM} -an -c copy fv.mp4',shell=True,check=True)
open('lu.txt','w').write("file '/tmp/p/fv.mp4'\nfile '/tmp/p/segv0.mp4'\n")
subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i','lu.txt','-f','f32le','-ar',str(SR),'-ac','2','-i','sv.f32','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart','filmv0.mp4'],check=True)
def sheet(ix,out,cols=11):
    t=[cv2.putText(cv2.resize(V[i],(180,318)),str(i),(3,20),0,.6,(0,0,255),2) for i in ix]
    while len(t)%cols:t.append(t[0]*0)
    cv2.imwrite(out,np.vstack([np.hstack(t[k:k+cols]) for k in range(0,len(t),cols)]))
NEW=nP;np.stack(V[:NEW]).tofile('vv.raw');print('memory length',NEW,len(V));import pickle;pickle.dump((MAP,MAP4,nM,nD,nE,nP,len(V)),open('mapv.pkl','wb'))
sheet(range(48,nM+6,3),'v1s.jpg');sheet(list(range(nE-3,nE+30))+list(range(nE+40,nE+62,2)),'u1.jpg');sheet((list(range(nE-2,nP,8))+list(range(nP-2,len(V),4))),'q12.jpg')
