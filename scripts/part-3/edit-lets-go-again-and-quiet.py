# Matches clip 1's first colours to the film's last frame and lets the match fade out over 1.5 s.
import cv2,numpy as np,glob,os,subprocess
os.system('rm -rf k1c;mkdir k1c;rm -f last.png;ffmpeg -v error -sseof -0.5 -i film-files/film-so-far-48s-part-2-edited.mp4 -update 1 last.png')
K=[cv2.imread(x).astype(np.float32) for x in sorted(glob.glob('k1/*.png'))]
L=cv2.imread('last.png').astype(np.float32);K=[cv2.resize(k,(L.shape[1],L.shape[0])) if k.shape!=L.shape else k for k in K]
fit=[np.polyfit(K[0][...,c].ravel()[::7],L[...,c].ravel()[::7],1) for c in range(3)];print(fit)
for i,k in enumerate(K):
    w=max(0,1-i/36);o=k.copy()
    for c in range(3):o[...,c]=k[...,c]*(1-w)+w*np.polyval(fit[c],k[...,c])
    cv2.imwrite(f'k1c/{i+1:03d}.png',np.clip(o+.5,0,255).astype(np.uint8))
# Joins Part 3 clips 1+2 to the film. Drops the doubled first frame of each clip, undoes the old fade-out, smooths the sound.
import numpy as np,subprocess
SR=48000;R='film-files/'
FILM=R+'film-so-far-48s-part-2-edited.mp4';C1=R+'part-3/raw-1-lets-go-again.mp4';C2=R+'part-3/raw-2-quiet.mp4'
def aud(f,af='anull'):
    return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-af',af,'-ac','2','-ar',str(SR),'-f','f32le','-'],capture_output=True,check=True).stdout,np.float32).reshape(-1,2).copy()
f,a=aud(FILM),aud(C1)
b=aud(C2,'highpass=f=170,highpass=f=170')   # takes out the low rumble, this moment should be quiet
n0,n1,n2=1156*2000,96*2000,64*2000   # 8 frames less: the still start of clip 2 runs at double speed
f=np.pad(f,((0,max(0,n0-len(f))),(0,0)))[:n0]
k=int(.4*SR);r=np.linspace(1,0,k);f[-k:]*=np.minimum(1/np.maximum(r,.125),8)[:,None]
out=np.zeros((n0+n1+n2,2),np.float32);out[:n0]=f
x=int(.06*SR)
a=a[2000:]                                   # clip 1 after its doubled frame
g=np.ones(len(a));g[:x]=np.linspace(0,1,x);t=int(.03*SR);g[-t:]=np.linspace(1,0,t)
out[n0-x:n0]*=np.linspace(1,.55,x)[:,None]
m=min(len(a),len(out)-n0);out[n0:n0+m]+=(a*g[:,None])[:m]
# a soft room tail so his last word does not stop dead
s=a[-int(.35*SR):]
for d,v in((.07,.28),(.13,.18),(.21,.10),(.31,.05)):
    q=n0+len(a)-len(s)+int(d*SR);w=s*v;w=w*np.minimum(1,np.arange(len(w))/(.1*SR))[:,None];w[-t:]*=np.linspace(1,0,t)[:,None];out[q:q+len(w)]+=w
b=b[18000:18000+n2];b[:x]*=np.linspace(0,1,x)[:,None];z=int(.08*SR);b[-z:]*=np.linspace(1,0,z)[:,None]
out[n0+n1:n0+n1+len(b)]+=b
pk=np.abs(out).max();print('peak',pk)
out=np.clip(out,-.98,.98);out.tofile('/tmp/p/s5.f32')
subprocess.run(['ffmpeg','-v','error','-y','-i',FILM,'-framerate','24','-i','/tmp/p/k1c/%03d.png','-framerate','24','-i','/tmp/p/k2/%03d.png','-f','f32le','-ar',str(SR),'-ac','2','-i','/tmp/p/s5.f32','-filter_complex',
r"[0:v]setsar=1,fps=24[a];[1:v]scale=480:848:out_color_matrix=bt601,format=yuv420p,trim=start_frame=1:end_frame=97,setpts=PTS-STARTPTS,setsar=1[b];[2:v]scale=480:848:out_color_matrix=bt601,format=yuv420p,select='between(n\,1\,72)*(gt(n\,16)+eq(mod(n\,2)\,0))',setpts=N/24/TB,setsar=1[c];[a][b][c]concat=n=3:v=1[v]",
'-map','[v]','-map','3:a','-r','24','-c:v','libx264','-crf','14','-preset','slow','-pix_fmt','yuv420p','-colorspace','smpte170m','-color_primaries','bt709','-color_trc','bt709','-c:a','aac','-b:a','192k','-movflags','+faststart','/tmp/p/film5.mp4'],check=True)
