# Part 4: hesi, spin, double clutch, bold -> ink -> bold. Joined to the 92 s film without re-encoding it.
import cv2,numpy as np,glob,subprocess,os,ink7
from ink7 import cam,ease,R,W,H,xx,yy
os.chdir('/tmp/p');SR=48000;FILM=R+'film-so-far-92s-back-to-the-present.mp4';rng=np.random.default_rng(3)
rd=lambda d:[cv2.imread(x) for x in sorted(glob.glob(d+'/*.png'))]
os.system(f'ffmpeg -v error -y -sseof -0.5 -i {FILM} -update 1 fe8.png');L=cv2.imread('fe8.png').astype(np.float32)
C,D,B,T=rd('y1'),rd('y2'),rd('w2'),rd('dc');A=None
A0=rd('w1');g=np.clip(L.reshape(-1,3).mean(0)/A0[0].reshape(-1,3).mean(0),.95,1.05);g2=(A0[-1]*g).reshape(-1,3).mean(0)/B[0].reshape(-1,3).mean(0)
B=[np.clip(x*g2,0,255).astype(np.uint8) for x in B];print('B gain',g2)
NF=2196;TA=rd('ft')[NF-2200:][:0] if 0 else rd('ft')
def wshoe(im):                                    # his black shoes -> white, as in the rest of the film
    f=im.astype(np.int32);mx=f.max(2);d=((mx<85)&(f[...,2]-f[...,0]<34)).astype(np.uint8);d[:int(.80*H)]=0
    o=cv2.dilate(cv2.morphologyEx(d,cv2.MORPH_OPEN,cv2.getStructuringElement(2,(9,9))),np.ones((5,5),np.uint8));d&=o
    k,l,st,c=cv2.connectedComponentsWithStats(d,connectivity=8);m=np.zeros_like(d)
    for q in range(1,k):
        if st[q,4]>90 and st[q,1]>.80*H+2 and st[q,4]<6000:m[l==q]=1
    a=cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.8)[...,None]
    return np.clip(im*(1-a)+np.float32([205,216,224])*a,0,255).astype(np.uint8)
import paint
B=[paint.fix(x,q) if q>=52 else x for q,x in enumerate(B)]
def pale(im):
    f=im.astype(np.float32);h=cv2.cvtColor(im,cv2.COLOR_BGR2HSV).astype(np.float32)
    m=np.clip((h[...,2]-165)/45,0,1)*np.clip((92-h[...,1])/30,0,1);m=cv2.GaussianBlur(m,(0,0),1.5)[...,None]
    y=f.mean(2,keepdims=True);t=np.array([222.7,235.5,241.6],np.float32);t=y*t/t.mean()*1.02
    return np.clip(f*(1-.68*m)+t*.68*m,0,255).astype(np.uint8)
T=[pale(x) for x in T];V=[];MAP=[]
def seg(X,k,a,b,f=lambda im,t:im,sp=1.):
    n=max(2,round((b-a)/sp));MAP.append((k,a,b,n))
    for i in range(n):V.append(f(X[min(b-1,int(a+(i+.5)*(b-a)/n))],i/(n-1)))
def zb(im,z,n=7):                                 # zoom blur: the camera keeps rushing forward through the cut
    return np.mean([cam(im,1+(z-1)*k/(n-1),.5,.55).astype(np.float32) for k in range(n)],0).astype(np.uint8)
vb=lambda im,n:cv2.blur(im,(1,n),borderType=cv2.BORDER_REFLECT)
# last frames of the new move: the camera dives at his back
off=len(TA)-2200;tail=[]
for q,z in zip(range(NF-5,NF),(1.05,1.18,1.42,1.8,2.3)):
    im=cam(TA[q+off],z,.62,.66);tail.append(zb(im,1+.09*(z-1)*2) if z>1.1 else im)
z0=lambda t,n:1+.30*max(0,1-t*n/6)**2
seg(C,1,1,56,lambda im,t:zb(cam(im,z0(t,54),.45,.5),1.12) if t*54<2 else cam(im,z0(t,54),.45,.5))
c0=len(V)
seg(C,1,56,72,lambda im,t:cam(im,1+.05*t*t,.55,.45))
seg(C,1,72,119,lambda im,t:cam(im,1.05+.33*ease(t),.55+.04*ease(t),.45-.06*ease(t)),1.3)
seg(D,3,2,24,lambda im,t:cam(im,1.38-.38*ease(t*1.05),.59-.09*ease(t*1.05),.39+.11*ease(t*1.05)),1.6)
c1=nh=len(V)
seg(D,3,24,43)
# one stride is left out, so it is a gather and two steps: the cut hides in the speed
a_,b_=cv2.blur(D[42],(45,3)).astype(np.float32),cv2.blur(cam(D[57],1.12,.6,.5),(45,3)).astype(np.float32)
V[-1]=cv2.blur(D[42],(25,1));V.append(np.clip(a_*.5+b_*.5,0,255).astype(np.uint8));MAP.append((3,57,58,1));cs=len(V)
seg(D,3,58,79,lambda im,t:cv2.blur(cam(im,1.12-.12*ease(t*1.5),.6-.1*ease(t*1.5),.5),(13,1)) if t<.04 else cam(im,1.12-.12*ease(t*1.5),.6-.1*ease(t*1.5),.5))
V[-1]=vb(V[-1],35);V[-2]=vb(V[-2],15);c2=len(V)
def up(im,t):
    o=cam(im,1.03+.62*(1-ease(t))**1.5,.42+.02*(1-t),.36+.09*ease(t));return vb(o,31) if t<.05 else vb(o,13) if t<.2 else o
MAP.append((2,52,60,8));V+=[up(B[int(57+k*3/8)],k/7) for k in range(8)]
print('hesi starts',0,'slow',c0,'burst',c1,'takeoff',c2)
# childhood and present trade places in the air: same move, same moment, faster and faster
n0=len(V);PLAN=[('b',5),('i',11),('b',10),('i',8),('b',7),('i',6),('b',5),('i',5),('b',5)]
tot=sum(n for _,n in PLAN);U=np.concatenate([np.linspace(22,46,tot-10,endpoint=False),np.linspace(46,50,10,endpoint=False)])
bold=lambda u:B[int(round(np.interp(u,[19,22,26,30,34,38,42,46],[59.5,60.5,63,72,79.5,86,91,120])))-1]
inkf=lambda u:T[int(u)-1]
SW=[];c=0
def hit(im,k,a):
    e=np.exp(-k/2.2);z=1.03+a*e;o=cam(im,z,.42,.45)
    M=np.float32([[1,0,9*a/.1*e*np.cos(k*2.6)],[0,1,7*a/.1*e*np.sin(k*2.6+1)]]);return cv2.warpAffine(o,M,(W,H),borderMode=cv2.BORDER_REFLECT)
F=np.hypot((xx-110)/W,(yy-190)/H);F=F/F.max()+.10*ink7.noise((110,1),(40,.4),(14,.08))
for w,(kd,n) in enumerate(PLAN):
    if w:SW.append(len(V))
    for k in range(n):
        u=U[c];c+=1;im=(bold if kd=='b' else inkf)(u)
        if w==1 and k<6:im=np.clip(ink7.layer(bold(u).astype(np.float32),im.astype(np.float32),F,(k+1.5)/6.5,.6),0,255).astype(np.uint8)   # the first time the ink pours out of the ball
        V.append(hit(im,k,.05+.012*w) if w else cam(im,1+.03*(k+1)/n,.42,.45))
SW.append(len(V));ix2=list(np.arange(49,66,.62))+list(np.arange(66,97,1.));k0=len(np.arange(49,66,.62))
for j,x in enumerate(ix2):
    t=ease((j-k0-12)/(len(ix2)-k0-13));o=cam(T[int(x)],1+.75*t,.5+.06*t,.5-.24*t);V.append(hit(T[int(x)],j,.16) if j<8 else o if j>=16 else cam(T[int(x)],1.03-.03*ease((j-7)/8),.42+.08*ease((j-7)/8),.45+.05*ease((j-7)/8)))
n1=len(V);z=1.75;w_,h_=W/z,H/z;x_=np.clip(.56*W-w_/2,0,W-w_);y_=np.clip(.26*H-h_/2,0,H-h_)
V+=ink7.burst([cam(T[q],1.75,.56,.26) for q in (97,98,99,100)],21,((262-x_)*z,(262-y_)*z));n2=len(V);V+=[ink7.pres(21+i) for i in range(16)]
print(len(V),nh,n0,SW,n1,n2)
# sound
def aud(f,af='anull'):return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-af',af,'-ac','2','-ar',str(SR),'-f','f32le','-'],capture_output=True,check=True).stdout,np.float32).reshape(-1,2).copy()
def ff(x,af):return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-f','f32le','-ar',str(SR),'-ac','2','-i','-','-af',af,'-f','f32le','-'],input=x.astype(np.float32).tobytes(),capture_output=True,check=True).stdout,np.float32).reshape(-1,2).copy()
N=len(V)*2000;S=np.zeros((N,2),np.float32)
def put(x,fr,g=1.,k=700):
    q=int(fr*2000);x=x[:N-q].copy();k=min(k,len(x)//3);x[:k]*=np.linspace(0,1,k)[:,None];x[-k:]*=np.linspace(1,0,k)[:,None];S[q:q+len(x)]+=x*g
def boom(fr,f0,dec,g):
    t=np.arange(int(dec*4*SR))/SR;y=np.sin(2*np.pi*(f0*t-f0*.35*t**2/(dec*4)))*np.exp(-t/dec)*np.minimum(1,t/.004);put(np.repeat(y[:,None],2,1),fr,g,20)
def wash(fr,dur,g):
    m=int(dur*SR);x=ff(rng.normal(size=(m,2))*.2,'lowpass=f=900,highpass=f=120,lowpass=f=1200')[:m];t=np.linspace(0,1,len(x));put(x/np.abs(x).max()*(np.sin(np.pi*t**.7)**2)[:,None],fr,g,20)
SN={1:aud(R+'part-4/raw-6-hesi-demon.mp4'),3:aud(R+'part-4/raw-7-to-the-rim.mp4'),2:aud(R+'part-4/raw-3-spin-double-clutch.mp4')};q=0
for k,a,b,m in MAP:
    x=SN[k][a*2000:b*2000];t=(b-a)/m
    if abs(t-1)>.01:x=ff(x,f'atempo={t:.4f}')
    put(x[:m*2000],q);q+=m
ink=aud(R+'part-3/raw-6-double-clutch.mp4','lowpass=f=5200,aecho=0.9:0.5:70|150:0.2|0.1')
lo=ff(ff(ink[21*2000:49*2000],f'atempo=0.7,atempo={28/tot/.7:.4f}'),'lowpass=f=1800');put(lo[:tot*2000],n0,.8)
bz=ff(SN[2][57*2000:117*2000],'highpass=f=200')
c=n0
for w,(kd,n) in enumerate(PLAN):
    if kd=='b':put(bz[(c-n0)*2000:(c-n0+n)*2000],c,.8,300)
    c+=n
for w,fr in enumerate(SW):                       # a drum hit on every change, rising
    boom(fr,62+6*w,.075,.26+.03*w);nz=rng.normal(size=(int(.05*SR),2))*np.exp(-np.arange(int(.05*SR))/SR/.012)[:,None];put(ff(nz,'lowpass=f=3500'),fr,.07+.008*w,10)
s1=ff(ink[49*2000:66*2000],'atempo=0.62');put(s1[:k0*2000],SW[-1],.8);put(ink[66*2000:101*2000],SW[-1]+k0,1.)
# his friend's shout from far away, over the fake
sh=ff(aud(R+'part-3/raw-4-rim-and-shout.mp4')[62*2000:113*2000],'highpass=f=350,lowpass=f=2300,aecho=0.8:0.7:180|360|540:0.5|0.32|0.2,apad=pad_dur=0.7');print('shout peak',np.abs(sh).max())
put(sh/np.abs(sh).max(),c1-40,.30,2000)
for q in range(3):                                # his heart while time stands still
    boom(c0+4+q*19,58,.07,.42);boom(c0+10+q*19,50,.06,.26)
wash(0,.5,.12);boom(cs+3,60,.07,.3);boom(cs+17,64,.08,.4);wash(c1-3,.55,.22);boom(c1,64,.12,.5);wash(c2-6,.5,.2)
boom(n1,72,.28,.6);wash(n1-1,1.4,.3)
am=aud(FILM)[-16*2000:]                           # street air under the hoop
boom(n2+3,60,.09,.35);put(ff(am,'lowpass=f=1500'),n2,.12,6000)
f=aud(FILM);nf=int(subprocess.run(f'ffprobe -v error -select_streams v -show_entries stream=nb_frames -of csv=p=0 {FILM}',shell=True,capture_output=True,text=True).stdout)*2000
nf=NF*2000;f=f[:nf];f[-1500:]*=np.linspace(1,0,1500)[:,None]
o=np.concatenate([f,S]);print('peak',np.abs(S).max());S=np.tanh(S*.9)/.95 if np.abs(S).max()>.97 else S
np.clip(np.concatenate([f,S]),-.98,.98).astype(np.float32).tofile('s11.f32')
p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','24','-i','-','-c:v','libx264','-crf','14','-preset','slow','-pix_fmt','yuv420p','-colorspace','smpte170m','-color_primaries','bt709','-color_trc','bt709','seg11.mp4'],stdin=subprocess.PIPE)
V0=V;KF=2185
for v in TA[KF+off:NF-5+off]+tail+V:p.stdin.write(v.tobytes())
p.stdin.close();p.wait()
subprocess.run(f'ffmpeg -v error -y -i {FILM} -an -c copy -frames:v {KF} fv11.mp4',shell=True,check=True)
open('l11.txt','w').write("file '/tmp/p/fv11.mp4'\nfile '/tmp/p/seg11.mp4'\n")
subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i','l11.txt','-f','f32le','-ar',str(SR),'-ac','2','-i','s11.f32','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart','film15.mp4'],check=True)
V=tail+V
ix=list(range(0,16))+list(range(16,c0,3))+list(range(c0,c1,4))+list(range(c1,n0+20))
s=[cv2.putText(cv2.resize(V[i],(180,318)),str(i-5),(3,20),0,.6,(0,0,255),2) for i in ix]
while len(s)%11:s.append(s[0]*0)
cv2.imwrite('q8.jpg',np.vstack([np.hstack(s[k:k+11]) for k in range(0,len(s),11)]))
