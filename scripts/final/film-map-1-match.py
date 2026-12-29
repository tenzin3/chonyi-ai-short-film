import subprocess as sp,numpy as np,cv2,json,os
R='film-files/'
C=['part-1/clip-1-finding-the-court','part-1/clip-1b-walk-to-the-fence','part-1/clip-2-watching','part-1/clip-3a-defender-comes-over','part-1/clip-3b-he-asks','part-1/clip-3c-chingy-answers','part-2/clip-1-2-picking-teams-face-off','part-2/climax/raw-1-his-eyes','part-2/climax/raw-2-explosion','part-2/climax/raw-3-step-back-block','part-2/climax-v2/raw-step-back-block','part-2/climax-v3/raw-1-step-back','part-2/climax-v3/raw-2-demon','part-2/climax-v3/raw-3-block','part-2/raw-after-the-block','part-3/raw-1-lets-go-again','part-3/raw-2-quiet','part-3/raw-3-three-scores','part-3/raw-4-rim-and-shout','part-3/raw-5-bank-shots','part-3/raw-6-double-clutch','part-3/raw-7-the-mala','part-3/raw-8-back-to-the-present','part-3/raw-9-shout-uniform','part-3/raw-10-mala-uniform','part-3/raw-11-scoring-uniform','part-4/raw-1-new-move','part-4/raw-2-hesi','part-4/raw-3-spin-double-clutch','part-4/raw-4-real-hesi','part-4/raw-5-going-inside','part-4/raw-6-hesi-demon','part-4/raw-7-to-the-rim','part-4/raw-8-demon-rises','part-4/raw-9-the-fall','part-4/raw-10-wanna-go-again']
def load(f):return np.frombuffer(sp.run(['ffmpeg','-v','error','-i',f,'-vf','fps=24,scale=96:170:flags=area','-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True).stdout,np.uint8).reshape(-1,170,96,3)
def feat(V):
    o=np.array([cv2.resize(v,(18,32),interpolation=cv2.INTER_AREA) for v in V]).astype(np.float32).reshape(len(V),-1);o-=o.mean(1,keepdims=True);return o/np.linalg.norm(o,axis=1,keepdims=True)
film=load(R+'film-so-far-119s-small-keychain.mp4');Q=feat(film);B=[];T=[];info={}
for ci,c in enumerate(C):
    f=R+c+'.mp4';p=json.loads(sp.run(['ffprobe','-v','error','-select_streams','v','-show_entries','stream=width,height,r_frame_rate,nb_frames,duration','-of','json',f],capture_output=True,text=True).stdout)['streams'][0];info[c]=p
    V=load(f)
    for mir in(0,1):
        W=V[:,:,::-1] if mir else V
        for z in(1,1.12,1.3,1.6):
            h,w=int(170/z),int(96/z)
            for ay in((.5,) if z==1 else(.2,.5,.8)):
                for ax in((.5,) if z==1 else(.2,.5,.8)):
                    y=int((170-h)*ay);x=int((96-w)*ax);B.append(feat(W[:,y:y+h,x:x+w]));T+=[(ci,i,mir,z,ax,ay) for i in range(len(V))]
B=np.vstack(B);T=np.array(T);best=[];
for a in range(0,len(Q),200):
    S=Q[a:a+200]@B.T;k=S.argmax(1);best+=[(float(S[i,j]),*T[j]) for i,j in enumerate(k)]
b=np.array(best);np.save('map.npy',b);json.dump(info,open('mapinfo.json','w'))
for c,p in info.items():print(c,p['width'],p['height'],p['r_frame_rate'],p['nb_frames'],p['duration'])
s=0;print('film frame range | s | clip | src frames | sim | mirrored | zoom')
for i in range(1,len(b)+1):
    if i==len(b) or b[i,1]!=b[i-1,1] or b[i,3]!=b[i-1,3] or abs(b[i,2]-b[i-1,2])>12:
        g=b[s:i];print(f"{s}-{i-1} {s/24:.2f} {C[int(g[0,1])]} {int(g[0,2])}->{int(g[-1,2])} sim {g[:,0].min():.2f}/{np.median(g[:,0]):.2f} m{int(g[0,3])} z{g[:,4].min():.2f}-{g[:,4].max():.2f}") if i-s>=3 or 1 else 0;s=i
