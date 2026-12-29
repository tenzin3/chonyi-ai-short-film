# Bag drop joined into the film after "Sure" (frame 483); tiny exact flag kept on the small bag; thud + jingle made from scratch.
import cv2,numpy as np,subprocess as sp
SR=48000;CUT=483
raw=sp.run('ffmpeg -v error -i base.mp4 -f rawvideo -pix_fmt bgr24 -'.split(),capture_output=True).stdout
V=np.frombuffer(raw,np.uint8).reshape(-1,848,480,3);print(V.shape)
B=np.load('bagF2.npy');n=len(B)
# --- track the small bag: top of the bag as template, small scale changes
G=[cv2.resize(cv2.cvtColor(V[CUT+i],cv2.COLOR_BGR2GRAY)[380:540,0:80],None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC) for i in range(110)]
bx0,by0,bx1,by1=16*4,(411-380)*4,37*4,(434-380)*4;T=G[0][by0:by1,bx0:bx1];pos=np.array([bx0,by0],float);tr=[]
for i,g in enumerate(G):
    best=(-1,)
    for s in np.arange(.94,1.13,.015):
        t=cv2.resize(T,None,fx=s,fy=s);x=max(int(pos[0])-20,0);y=max(int(pos[1])-14,0);w=g[y:y+t.shape[0]+44,x:x+t.shape[1]+40]
        if w.shape[0]<t.shape[0] or w.shape[1]<t.shape[1]:continue
        r=cv2.matchTemplate(w,t,cv2.TM_CCOEFF_NORMED);_,v,_,p=cv2.minMaxLoc(r)
        if v>best[0]:best=(v,x+p[0],y+p[1],s)
    if best[0]<.80:print('track ends at',i,best);break
    pos=np.array(best[1:3],float);tr.append(best)
tr=np.array(tr);k=np.ones(5)/5;sm=lambda v:np.convolve(np.pad(v,2,'edge'),k,'valid')
X,Y,S=[sm(tr[:,j]) for j in(1,2,3)];X-=X[0]-bx0;Y-=Y[0]-by0;S/=S[0]
ex=np.arange(1,11);v=lambda A:np.concatenate([A,A[-3]+(ex+2)*np.polyfit(range(6),A[-8:-2],1)[0]]);X,Y,S=v(X),v(Y),np.concatenate([S,np.full(10,S[-3])])
tr=np.vstack([tr,np.repeat(tr[-1:],10,0)])   # the flag keeps going until it has left the picture
print([(i,round(tr[i,0],2),round(X[i]/4,1),round(Y[i]/4+380,1),round(S[i],2)) for i in range(0,len(tr),8)])
tiny=np.load('tiny2.npy');sx,sy=480/1080,848/1908;W2=V[CUT:CUT+len(tr)].copy()
for i in range(len(tr)):
    s=S[i];ox,oy=bx0/4,by0/4+380;nx,ny=X[i]/4,Y[i]/4+380
    # flag px (1080 space) -> film px, drawn at 4x and reduced
    M=np.array([[s*sx*4,0,(nx-s*ox)*4],[0,s*sy*4,(ny-s*oy)*4]],np.float32)
    o=cv2.warpAffine(tiny,M,(480,848*4)[0:1]+(848*4,),flags=cv2.INTER_LINEAR);o=cv2.resize(o,(120,848),interpolation=cv2.INTER_AREA)
    al=o[...,3:]/255;f=W2[i,:,:120].astype(np.float32);W2[i,:,:120]=(f*(1-al)+o[...,:3]).clip(0,255).round()
out=np.concatenate([V[:CUT],B,W2,V[CUT+len(tr):]])
# --- sound
a=np.frombuffer(sp.run('ffmpeg -v error -i base.mp4 -f f32le -ac 2 -ar 48000 -'.split(),capture_output=True).stdout,np.float32).reshape(-1,2).astype(float)
c=CUT*2000;L=n*2000;rng=np.random.default_rng(4);t=np.arange(int(1.2*SR))/SR
def bp(x,lo,hi):
    X=np.fft.rfft(x);f=np.fft.rfftfreq(len(x),1/SR);X*=1/(1+(lo/np.maximum(f,1))**4)/(1+(f/hi)**4);return np.fft.irfft(X,len(x))
rms=lambda x:np.sqrt((x**2).mean());print('level before/after cut',rms(a[c-12000:c]),rms(a[c:c+24000]),'peak',abs(a).max())
# quiet court sound underneath: the film's own ambience around the cut, crossfaded
def quiet(lo,hi):
    b=min(range(lo,hi,2400),key=lambda i:rms(a[i:i+16000]));return a[b:b+16000]
q=quiet(c-90000,c+60000);print('ambience',rms(q));bed=np.zeros((L+4800,2));p=0;xf=4000;wi=np.sin(np.linspace(0,np.pi/2,xf))[:,None]
while p<L+4800:
    s=q.copy();s=s if (p//12000)%2==0 else s[::-1].copy();s[:xf]*=wi;s[-xf:]*=wi[::-1];e=min(len(s),L+4800-p);bed[p:p+e]+=s[:e];p+=16000-xf
fx=np.zeros((L+SR,2));N=lambda k:rng.standard_normal(k)
def add(s,at,g,pan=0):
    i=int(at*SR);e=min(len(s),len(fx)-i);fx[i:i+e]+=s[:e,None]*g*np.array([1-pan,1+pan])
w=bp(N(int(.42*SR)),300,2600)*np.hanning(int(.42*SR))**1.5;add(w/abs(w).max(),.05,.10)                 # camera whip
LANDs=(16-1)/24
th=np.sin(2*np.pi*(62*t+26*(1-np.exp(-t*28))/28*1))*np.exp(-t*17);cl=bp(N(len(t)),120,900)*np.exp(-t*26);cl/=abs(cl).max();sc=bp(N(len(t)),900,4200)*np.exp(-t*34);sc/=abs(sc).max()
hit=.75*th+.55*cl+.18*sc;hit[:96]*=np.linspace(0,1,96);add(hit/abs(hit).max(),LANDs,.50)
r=bp(N(int(.35*SR)),700,3500)*np.hanning(int(.35*SR));add(r/abs(r).max(),LANDs+.12,.035)               # cloth settling
def ting(f,d):return sum(g*np.sin(2*np.pi*f*m*t+rng.random()*6)*np.exp(-t*d*(1+.5*j)) for j,(m,g) in enumerate([(1,1),(1.52,.6),(2.31,.45),(3.17,.25)]))
for at,f,g in[(0,3150,.075),(.07,3700,.05),(.16,2900,.055),(.33,3450,.045),(.38,4050,.03),(.66,3150,.032),(.98,3600,.022),(1.3,3200,.013)]:add(.8*ting(f*(1+.01*rng.standard_normal()),26)*np.minimum(t*1500,1),LANDs+.02+at,g/2.3,-.35)
w=bp(N(int(.9*SR)),250,2200)*np.hanning(int(.9*SR))**1.5;add(w/abs(w).max(),64/24,.09)       # camera pulls back
A=np.concatenate([a[:c],np.zeros((L,2)),a[c:]]);x=2400;r=np.linspace(0,1,x)[:,None]
A[c:c+L]+=bed[:L]*1.0;A[c:c+480]*=1
A[c:c+L+SR]+=fx
# short equal fades so the ambience does not click at either end
for e in(c,c+L):
    d=A[e]-A[e-1];A[e:e+240]-=d*np.linspace(1,0,240)[:,None]
print('peak',abs(A).max());chk=np.ones(len(A),bool);chk[c:c+L+SR]=0;B0=np.concatenate([a[:c],np.zeros((L,2)),a[c:]]);print('rest of the sound changed by',abs(A-B0)[chk].max())
A=np.clip(A,-.98,.98);open('a23.raw','wb').write(A.astype(np.float32).tobytes())
def enc(F,snd,o):
    open('s.raw','wb').write(snd.astype(np.float32).tobytes())
    p=sp.Popen(f'ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s 480x848 -r 24 -i - -f f32le -ac 2 -ar 48000 -i s.raw -c:v libx264 -preset slow -crf 13 -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart {o}'.split(),stdin=sp.PIPE)
    p.stdin.write(F.tobytes());p.stdin.close();assert p.wait()==0
enc(out,A,'film25.mp4');enc(out[CUT:CUT+n],A[c:c+L],'bagclip2.mp4');enc(out[CUT-72:CUT+n+96],A[c-144000:c+L+192000],'bagjoin2.mp4');print(out.shape)
sh=[380+0]; fr=[CUT-1,CUT]+[CUT+n-2,CUT+n-1,CUT+n,CUT+n+1]
cv2.imwrite('j1.jpg',np.hstack([cv2.resize(out[i],(300,530)) for i in fr]))
cv2.imwrite('j2.jpg',np.vstack([np.hstack([cv2.resize(out[CUT+n+i][380:510,0:100],(200,260),interpolation=cv2.INTER_CUBIC) for i in range(r,r+8)]) for r in(76,84)]))
