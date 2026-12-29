import cv2,numpy as np,subprocess,os
C='film-files/part-2/climax/';F='film-files/'
W,H=480,848;SR=48000;rng=np.random.RandomState(4)
def load(d,n):return [cv2.imread(f'/tmp/p/{d}/{i:03d}.png') for i in range(1,n+1)]
ey,ex,sb=load('ey',73),load('ex',133),load('sb',97)
def aud(f):
    r=subprocess.run(['ffmpeg','-v','error','-i',f,'-ac','2','-ar',str(SR),'-f','f32le','-'],capture_output=True).stdout
    return np.frombuffer(r,np.float32).reshape(-1,2)
ae,ax,as_=[aud(C+x) for x in('raw-1-his-eyes.mp4','raw-2-explosion.mp4','raw-3-step-back-block.mp4')]
def seg(a,s,n,out):   # source frames s..s+n -> out frames, pitch kept
    x=a[int(s/24*SR):int((s+n)/24*SR)];t=n/out
    if abs(t-1)>.01:
        r=subprocess.run(['ffmpeg','-v','error','-f','f32le','-ar',str(SR),'-ac','2','-i','-','-af',f'atempo={t:.4f}','-f','f32le','-'],input=x.astype(np.float32).tobytes(),capture_output=True).stdout
        x=np.frombuffer(r,np.float32).reshape(-1,2)
    L=int(out/24*SR);y=np.zeros((L,2),np.float32);m=min(L,len(x));y[:m]=x[:m]
    k=int(.006*SR);r=np.linspace(0,1,k)[:,None];y[:k]*=r;y[-k:]*=r[::-1];return y
def tf(im,z=1,cx=.5,cy=.5,dx=0,dy=0):
    M=np.float32([[z,0,cx*W*(1-z)+dx],[0,z,cy*H*(1-z)+dy]])
    return cv2.warpAffine(im,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
V=[];A=[]
def add(fr,s,n,out,a,fx=None,g=None):
    for i in range(out):
        im=fr[min(s+int((i+.5)*n/out),s+n-1)]
        V.append(fx(im,i) if fx else im)
    y=seg(a,s,n,out)
    A.append(y*g(len(y)) if g else y)
add(ey,0,69,69,ae)
add(ex,13,13,13,ax)
add(ex,26,36,24,ax,lambda im,i:im[:,::-1].copy())
add(ex,72,26,13,ax)
def slam(im,i):
    k=max(0,1-abs(i-4)/6) if i>=3 else 0
    return tf(im,1+.05*k,dx=rng.uniform(-7,7)*k,dy=rng.uniform(-9,9)*k) if k else im
add(ex,98,9,8,ax,slam)
add(ex,107,13,11,ax)
def post(im,inv):
    g=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(0,0),1)
    hs=cv2.cvtColor(im,cv2.COLOR_BGR2HSV);o=((hs[...,0]<14)&(hs[...,1]>165)&(hs[...,2]>150))
    o=cv2.medianBlur(o.astype(np.uint8)*255,5)>0
    o=cv2.morphologyEx(o.astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(19,19)))>0
    K=np.array([28,30,30]);R=np.array([215,238,248]);O=np.array([38,104,232])
    d=g<118
    out=np.where(d[...,None],R if inv else K,O if inv else R)
    out[o]=K if inv else O
    return out.astype(np.uint8)
n3=load('n3',97);an=aud('film-files/part-2/climax-v2/raw-step-back-block.mp4')
S0=13
def zm(k): # slow push-in while he rises
    p=np.clip((k-26)/60,0,1);p=p*p*(3-2*p);return 1+.32*p
def cam(im,z,dx=0,dy=0):return tf(im,z,.42,.40,dx,dy)
fr=[cam(n3[k],zm(k)) for k in range(S0,91)]
fr+=[cam(post(n3[91],False),1.44),cam(post(n3[92],True),1.44,-8,10)]
for a in range(16):
    k=min(91+a//2,96);d=max(0,1-a/9)
    fr.append(cam(n3[k],1.32+.09*d,rng.uniform(-13,13)*d,rng.uniform(-15,15)*d))
V+=fr
x=an[int(S0/24*SR):];L=int(len(fr)/24*SR);y=np.zeros((L,2),np.float32);m=min(L,len(x));y[:m]=x[:m]
k=int(.25*SR);y[m-k:m]*=np.linspace(1,0,k)[:,None];y[:288]*=np.linspace(0,1,288)[:,None];A.append(y)
n=len(V);print(n,n/24)
snd=np.clip(np.concatenate(A),-1,1)
def write(v,s,out):
    s.astype(np.float32).tofile('/tmp/p/s.f32')
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','24','-i','-','-f','f32le','-ar',str(SR),'-ac','2','-i','/tmp/p/s.f32','-c:v','libx264','-crf','14','-preset','slow','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart',out],stdin=subprocess.PIPE)
    for f in v:p.stdin.write(f.tobytes())
    p.stdin.close();p.wait()
write(V,snd,'/tmp/p/climax2.mp4')
os.makedirs('/tmp/p/film',exist_ok=True)
subprocess.run(['ffmpeg','-v','error','-y','-i',F+'film-so-far-27s.mp4','/tmp/p/film/%04d.png'])
fl=[cv2.imread(f'/tmp/p/film/{i:04d}.png') for i in range(1,653)]
fa=aud(F+'film-so-far-27s.mp4');L=int(652/24*SR);y=np.zeros((L,2),np.float32);m=min(L,len(fa));y[:m]=fa[:m];y[-480:]*=np.linspace(1,0,480)[:,None]
write(fl+V,np.concatenate([y,snd]),'/tmp/p/film2.mp4')
ids=[132,134,136,137,138,139,141,145,150,155,160,165,170,175,180,185,190,195,200,205,209,212,214,215,216,217,218,219,221,224,228,232]
t=[cv2.resize(V[i],(200,353)) for i in ids if i<n]
while len(t)%8:t.append(t[0]*0)
cv2.imwrite('/tmp/p/ed.jpg',np.vstack([np.hstack(t[i:i+8]) for i in range(0,len(t),8)]))
