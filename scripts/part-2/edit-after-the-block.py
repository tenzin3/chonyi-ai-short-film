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
exec(open('/tmp/p/plan4.py').read())
snd=np.concatenate(A);snd=snd+EX(len(snd)) if 'EX' in globals() else snd
snd=np.tanh(snd*1.0/.98)*.98
def write(v,s,out):
    s.astype(np.float32).tofile('/tmp/p/s.f32')
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','24','-i','-','-f','f32le','-ar',str(SR),'-ac','2','-i','/tmp/p/s.f32','-c:v','libx264','-crf','14','-preset','slow','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart',out],stdin=subprocess.PIPE)
    for f in v:p.stdin.write(f.tobytes())
    p.stdin.close();p.wait()
write(V,snd,'/tmp/p/climax4.mp4');print(len(V),len(V)/24)
import os
if not os.path.exists('/tmp/p/film/0652.png'):
    os.makedirs('/tmp/p/film',exist_ok=True);subprocess.run(['ffmpeg','-v','error','-y','-i',F+'film-so-far-27s.mp4','/tmp/p/film/%04d.png'])
fl=[cv2.imread(f'/tmp/p/film/{i:04d}.png') for i in range(1,653)]
fa=aud(F+'film-so-far-27s.mp4');L=int(652/24*SR);y=np.zeros((L,2),np.float32);m=min(L,len(fa));y[:m]=fa[:m];y[-480:]*=np.linspace(1,0,480)[:,None]
write(fl+V,np.concatenate([y,snd]),'/tmp/p/film4.mp4')
print('i4',i4)
t=[cv2.resize(V[min(i,len(V)-1)],(180,318)) for i in range(i4-4,i4+18,2)]
cv2.imwrite('/tmp/p/q.jpg',np.hstack(t))
m=snd.mean(1);q=int((i4/24-.5)*SR);print([round(float(np.abs(m[i:i+2400]).max()),2) for i in range(q,len(m),2400)])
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
A=[(_snd*g[:,None]).astype(np.float32)]
import sys;sys.path.insert(0,'/tmp/p')
from shoes import fix
c4=[fix(x,i+1) for i,x in enumerate(load('j5'))];a4=aud(F+'part-2/clip-after-the-block-raw.mp4');i4=len(V)
add(c4,a4,1,8,4)          # still start, twice as fast
def sh(im,i):
    k=max(0,1-i/7);return tf(im,1+.05*k,dx=rng.uniform(-9,9)*k,dy=rng.uniform(-10,10)*k)
add(c4,a4,8,18,10,sh)
add(c4,a4,18,69,51)
j=lambda im,i:tf(im,1+.07*(i/38)**1.3,.55,.55)
add(c4,a4,69,97,38,j)
y=A[-1];k=int(.4*SR);y[-k:]*=np.linspace(1,0,k)[:,None]
import cv2,numpy as np
def fix(im,n):
    y0=np.interp(n,[17,20,21,22,23,24,25,26,60],[520,532,640,648,690,745,785,762,745]) if n>=17 else 999
    if n>54 or n<17:return im
    f=im.astype(np.int32);mx=f.max(2);d=((mx<100)&(f[...,2]-f[...,0]<34)).astype(np.uint8)
    d[:int(y0)]=0;d[:,:(300 if n<23 else 160)]=0
    d=cv2.morphologyEx(d,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    o=cv2.dilate(cv2.morphologyEx(d,cv2.MORPH_OPEN,cv2.getStructuringElement(2,(11,11))),np.ones((5,5),np.uint8));d&=o
    k,l,s,c=cv2.connectedComponentsWithStats(d,connectivity=8);m=np.zeros_like(d)
    for i in range(1,k):
        if s[i,4]>60:m[l==i]=1
    # keep out of the leg shadows
    a=cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.8)[...,None]
    g=cv2.medianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),7).astype(np.float32)
    s=np.clip((g-22)/12,0,1);sh=(.88+.12*s)[...,None]
    w=np.float32([222,232,238])*sh
    return np.clip(im*(1-a)+w*a,0,255).astype(np.uint8)
if __name__=='__main__':
    t=[fix(cv2.imread(f'j5/{i:03d}.png'),i)[480:848] for i in (16,18,19,20,21,22,23,24,25,26,28,31,34,40,46,50)]
    cv2.imwrite('q.jpg',np.vstack([np.hstack(t[k:k+4]) for k in range(0,16,4)]))
