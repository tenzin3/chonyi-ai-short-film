# the demon rises only when he gets closer: new clip z1 goes in at film frame 2196, and the old scene goes on from frame 2219
import cv2,numpy as np,subprocess as sp,os,sys
os.chdir('/tmp/p');SRC,OUT=sys.argv[1],sys.argv[2];OFF=int(sys.argv[3]) if len(sys.argv)>3 else 0   # OFF: frames the film grew before this scene
W,H,F,SR=480,848,2000,48000;P,Q=2196+OFF,2219+OFF
ease=lambda t:(lambda t:t*t*(3-2*t))(np.clip(t,0,1))
aud=lambda f,af='anull':np.frombuffer(sp.run(['ffmpeg','-v','error','-i',f,'-af',af,'-ac','2','-ar','48000','-f','f32le','-'],capture_output=True,check=True).stdout,np.float32).reshape(-1,2).copy()
kf=[int(float(l.split(',')[0])*24+.5) for l in sp.run(['ffprobe','-v','error','-select_streams','v','-show_entries','packet=pts_time,flags','-of','csv=p=0',SRC],capture_output=True,text=True).stdout.split() if 'K' in l]
K0=max(k for k in kf if k<=P);K1=min(k for k in kf if k>=Q);print('keyframes',K0,K1)
def dec(a,b):return np.frombuffer(sp.run(['ffmpeg','-v','error','-i',SRC,'-vf',f'trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS','-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True).stdout,np.uint8).reshape(-1,H,W,3)
pre,post=dec(K0,P),dec(Q,K1);Z=[cv2.imread(f'z1/{i:03d}.png') for i in range(1,122)]
print('last new frame against the kept scene, mean difference',np.abs(Z[120].astype(float)-post[0]).mean().round(2),'color',Z[120].reshape(-1,3).mean(0).round(1),post[0].reshape(-1,3).mean(0).round(1))
g=post[0].reshape(-1,3).astype(float).mean(0)/Z[120].reshape(-1,3).mean(0)
def cam(im,z,px,py):
    w,h=W/z,H/z;x=np.clip(px*W-w/2,0,W-w);y=np.clip(py*H-h/2,0,H-h);return cv2.warpAffine(im,np.float32([[z,0,-x*z],[0,z,-y*z]]),(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
V=[]
for i in range(120):
    im=np.clip(Z[i]*(1+(g-1)*ease((i-92)/24)),0,255).astype(np.uint8);z=1+.30*max(0,1-i/6)**2
    im=cam(im,z,.45,.5) if z>1 else im
    if i<2:im=np.mean([cam(im,1+.12*k/6,.5,.55).astype(np.float32) for k in range(7)],0).astype(np.uint8)
    if 71<=i<92:im=cam(im,1.0+.05*ease((i-71)/21),.5,.42)                    # the camera creeps toward his eyes
    V.append(im)
N=len(V);p=sp.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','24','-i','-','-c:v','libx264','-crf','12','-preset','slow','-pix_fmt','yuv420p','-colorspace','smpte170m','-color_primaries','bt709','-color_trc','bt709','z_b.mp4'],stdin=sp.PIPE)
for v in list(pre)+V+list(post):p.stdin.write(v.tobytes())
p.stdin.close();p.wait();n=len(pre)+N+len(post)
run=lambda c:sp.run(c,shell=True,check=True)
run(f'ffmpeg -v error -y -i {SRC} -frames:v {K0} -an -c copy z_a.mp4');run(f'ffmpeg -v error -y -ss {K1/24+.001:.4f} -i {SRC} -an -c copy -avoid_negative_ts make_zero z_c.mp4')
open('jz.txt','w').write(f"file 'z_a.mp4'\nduration {K0/24:.6f}\nfile 'z_b.mp4'\nduration {n/24:.6f}\nfile 'z_c.mp4'\n")
a=aud(SRC);z=aud('film-files/part-4/raw-8-demon-rises.mp4')[:N*F+2400]
rms=lambda x:np.sqrt((x**2).mean());print('sound: before',rms(a[(P-48)*F:P*F]).round(4),'new',rms(z).round(4),'peak',np.abs(z).max().round(3),'after',rms(a[Q*F:(Q+24)*F]).round(4))
z=np.concatenate([z,np.zeros((max(0,N*F+2400-len(z)),2),np.float32)]);z=z*min(1.6,.9/np.abs(z).max())
for at,f0,dec_,vol in((44,50,.22,.34),(58,46,.30,.42),(71,58,.07,.5),(77,50,.07,.36),(83,58,.07,.5),(89,50,.07,.36)):   # the demon rises, then his heart in the close-up
    t=np.arange(int(dec_*4*SR))/SR;b=np.sin(2*np.pi*(f0*t-f0*.35*t**2/(dec_*4)))*np.exp(-t/dec_)*np.minimum(1,t/.004)*vol;s=at*F;e=min(len(b),len(z)-s);z[s:s+e]+=b[:e,None].astype(np.float32)
z=np.where(np.abs(z)>.8,np.sign(z)*(.8+.14*np.tanh((np.abs(z)-.8)/.14)),z)
o=np.zeros((len(a)+(N-(Q-P))*F,2),np.float32);o[:P*F]=a[:P*F];k=2400;w=np.linspace(0,1,k)[:,None]
o[P*F:P*F+N*F]=z[:N*F];o[P*F:P*F+k]=a[P*F:P*F+k]*(1-w)+z[:k]*w;s=P*F+N*F;o[s:]=a[Q*F:];o[s:s+k]=o[s:s+k]*w+z[N*F:N*F+k]*(1-w);o.tofile('jz.f32')
run(f"ffmpeg -v error -y -f concat -safe 0 -i jz.txt -f f32le -ar 48000 -ac 2 -i jz.f32 -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -movflags +faststart {OUT}")
