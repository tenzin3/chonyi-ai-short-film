import cv2,numpy as np,subprocess,glob
F='film-files/';D=F+'part-2/climax-v3/'
W,H=480,848;SR=48000;rng=np.random.RandomState(4)
def load(d):return [cv2.imread(x) for x in sorted(glob.glob(f'/tmp/p/{d}/*.png'))]
def aud(f):
    r=subprocess.run(['ffmpeg','-v','error','-i',f,'-ac','2','-ar',str(SR),'-f','f32le','-'],capture_output=True).stdout
    return np.frombuffer(r,np.float32).reshape(-1,2)
def ff(x,af):
    r=subprocess.run(['ffmpeg','-v','error','-f','f32le','-ar',str(SR),'-ac','2','-i','-','-af',af,'-f','f32le','-ar',str(SR),'-'],input=x.astype(np.float32).tobytes(),capture_output=True).stdout
    return np.frombuffer(r,np.float32).reshape(-1,2)
def tf(im,z=1,cx=.5,cy=.5,dx=0,dy=0):
    M=np.float32([[z,0,cx*W*(1-z)+dx],[0,z,cy*H*(1-z)+dy]])
    return cv2.warpAffine(im,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
def post(im,inv):
    g=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(0,0),1)
    hs=cv2.cvtColor(im,cv2.COLOR_BGR2HSV);o=((hs[...,0]<14)&(hs[...,1]>165)&(hs[...,2]>150))
    o=cv2.medianBlur(o.astype(np.uint8)*255,5)
    o=cv2.morphologyEx(o,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(9,9)))>0
    K=np.array([28,30,30]);R=np.array([215,238,248]);O=np.array([38,104,232]);d=g<95
    out=np.where(d[...,None],R if inv else K,O if inv else R);out[o]=K if inv else O
    return out.astype(np.uint8)
V=[];A=[np.zeros((0,2),np.float32)];XF=int(.012*SR)
def add(fr,a,s,e,out,fx=None): # 0-based source frames s..e-1
    n=e-s
    for i in range(out):
        im=fr[min(s+int((i+.5)*n/out),e-1)];V.append(fx(im,i) if fx else im)
    x=a[int(s/24*SR):int(e/24*SR)+XF];t=n/out
    if abs(t-1)>.01:x=ff(x,f'atempo={t:.4f}')
    L=len(V)*SR//24-sum(map(len,A));y=np.zeros((L,2),np.float32);m=min(L,len(x));y[:m]=x[:m]
    k=int(.006*SR);r=np.linspace(0,1,k)[:,None];y[:k]*=r;y[m-k:m]*=r[::-1];A.append(y)
s0,c1,c2,c3=[load(d) for d in('j0','j1','j2','j3')]
a0=aud(D+'scenes-1-2-plus-step-back.mp4');a1,a2,a3=[aud(D+f) for f in('raw-1-step-back.mp4','raw-2-demon.mp4','raw-3-block.mp4')]
exec(open('/tmp/p/plan.py').read())
snd=np.concatenate(A);snd=snd+EX(len(snd)) if 'EX' in globals() else snd
snd=np.tanh(snd*1.0/.98)*.98
def write(v,s,out):
    s.astype(np.float32).tofile('/tmp/p/s.f32')
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','24','-i','-','-f','f32le','-ar',str(SR),'-ac','2','-i','/tmp/p/s.f32','-c:v','libx264','-crf','14','-preset','slow','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart',out],stdin=subprocess.PIPE)
    for f in v:p.stdin.write(f.tobytes())
    p.stdin.close();p.wait()
write(V,snd,'/tmp/p/climax3.mp4');print(len(V),len(V)/24)
import os
if not os.path.exists('/tmp/p/film/0652.png'):
    os.makedirs('/tmp/p/film',exist_ok=True);subprocess.run(['ffmpeg','-v','error','-y','-i',F+'film-so-far-27s.mp4','/tmp/p/film/%04d.png'])
fl=[cv2.imread(f'/tmp/p/film/{i:04d}.png') for i in range(1,653)]
fa=aud(F+'film-so-far-27s.mp4');L=int(652/24*SR);y=np.zeros((L,2),np.float32);m=min(L,len(fa));y[:m]=fa[:m];y[-480:]*=np.linspace(1,0,480)[:,None]
write(fl+V,np.concatenate([y,snd]),'/tmp/p/film3.mp4')
print('i2',i2,'i3',i3,'hit',hit,'rev',rev)
t=[]
for i in list(range(124,i2+14,3))+list(range(i3-2,i3+6))+list(range(hit-3,len(V),2)):
    im=cv2.resize(V[min(i,len(V)-1)],(150,265));cv2.putText(im,str(i),(3,20),0,.6,(0,0,255),2);t.append(im)
while len(t)%13:t.append(t[0]*0)
cv2.imwrite('/tmp/p/ed3.jpg',np.vstack([np.hstack(t[i:i+13]) for i in range(0,len(t),13)]))
m=snd.mean(1);print([round(float(np.abs(m[i:i+4800]).max()),2) for i in range(0,len(m),4800)])
V+=s0;A.append(a0[:126*SR//24].copy())
def z1(im,i):return im
add(c1,a1,1,21,20)
add(c1,a1,21,37,8)        # slide twice as fast: no travelling
add(c1,a1,37,60,27)
add(c1,a1,60,97,13)
i2=len(V)
add(c2,a2,1,29,14)
add(c2,a2,29,145,116)
i3=len(V)
add(c3,a3,1,22,13)        # the lunge, faster
add(c3,a3,22,25,3)
hit=len(V)
def hitfx(im,i):
    if i==0:return tf(post(im,False),1.10)
    if i==1:return tf(post(im,True),1.16,dx=-9,dy=11)
    k=max(0,1-i/12);return tf(im,1.03+.10*k,dx=rng.uniform(-16,16)*k,dy=rng.uniform(-18,18)*k)
add(c3,a3,25,36,13,hitfx)
add(c3,a3,36,57,18)
rev=len(V)
def pu(im,i):return tf(im,1+.0035*i,.55,.42)
add(c3,a3,57,96,30,pu)
def EX(n):
    e=np.zeros((n,2),np.float32)
    # the ball's deep bounce from the eyes scene comes back as a heartbeat
    b=ff(a0[int(.10*SR):int(.62*SR)],'asetrate=%d,aresample=%d,lowpass=f=240'%(SR*.72,SR));b=b/np.abs(b).max()
    b=b*np.linspace(1,0,len(b))[:,None]
    t=i2/24+.35;end=(hit-9)/24;gap=1.15
    while t<end:
        p=(t-i2/24)/(end-i2/24)
        for o,g in((0,1),(.2,.6)):
            q=int((t+o)*SR);m=min(len(b),n-q)
            if t+o<end:e[q:q+m]+=b[:m]*g*(.30+.25*p)
        t+=gap;gap=max(.5,gap*.86)
    # the hit: low boom and a crack
    q=int(hit/24*SR);T=np.arange(int(1.1*SR))/SR
    f=38+70*np.exp(-T*14);bo=np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-T*4.5)*.75
    cr=rng.normal(size=len(T))*np.exp(-T*38)*.35;h=(bo+cr)[:,None];m=min(len(h),n-q);e[q:q+m]+=h[:m]
    return e
_snd=np.concatenate(A)
g=np.ones(len(_snd));q=int(hit/24*SR);k=int(.03*SR);w=int(.19*SR)
g[q-w:q]=.0;g[q-w-k:q-w]=np.linspace(1,0,k);g[q:q+int(.5*SR)]=1.5
g[-int(.3*SR):]*=np.linspace(1,0,int(.3*SR))
A=[(_snd*g[:,None]).astype(np.float32)]
