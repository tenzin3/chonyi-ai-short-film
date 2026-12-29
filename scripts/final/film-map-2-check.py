# how much of the film is a source frame as it is (cut, speed, mirror), measured at full size
import subprocess as sp,numpy as np,cv2
exec(open('map.py').read().split("def load")[0])
b=np.load('map.npy')
def full(f):return np.frombuffer(sp.run(['ffmpeg','-v','error','-i',f,'-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True).stdout,np.uint8).reshape(-1,848,480,3)
F=full(R+'film-so-far-119s-small-keychain.mp4');err=np.full(len(F),99.);src=np.zeros(len(F),int)
sm=lambda x:cv2.GaussianBlur(cv2.resize(x,(240,424),interpolation=cv2.INTER_AREA).astype(np.float32),(0,0),1)
for ci in np.unique(b[:,1]).astype(int):
    ids=np.where(b[:,1]==ci)[0];V=full(R+C[ci]+'.mp4')
    for i in ids:
        f=sm(F[i]);k=int(b[i,2])
        for j in range(max(0,k-2),min(len(V),k+3)):
            v=sm(V[j][:,::-1] if b[i,3] else V[j]);g=(f.mean((0,1))/np.maximum(v.mean((0,1)),1));e=np.abs(f-v*g).mean()
            if e<err[i]:err[i]=e;src[i]=j
np.save('err.npy',err);np.save('src.npy',src)
ok=err<4;print('as is',ok.sum(),ok.mean())
s=0
for i in range(1,len(ok)+1):
    if i==len(ok) or ok[i]!=ok[i-1] or (ok[i] and b[i,1]!=b[i-1,1]):
        print(f"{s}-{i-1} {s/24:.1f}s {'AS IS '+C[int(b[s,1])]+f' {src[s]}->{src[i-1]}' if ok[s] else 'edited'} err {np.median(err[s:i]):.1f}");s=i
