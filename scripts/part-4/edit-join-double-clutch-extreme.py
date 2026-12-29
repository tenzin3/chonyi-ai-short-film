# full film = film15 untouched up to frame 2337 (a keyframe), then the last frames before the double clutch + the new double clutch
import subprocess as sp,numpy as np,cv2
F=2000;K=2337;CUT=2366;run=lambda *a:sp.run(['ffmpeg','-v','error','-y',*a],check=True)
aud=lambda f:np.frombuffer(sp.run(['ffmpeg','-v','error','-i',f,'-ac','2','-ar','48000','-f','f32le','-'],capture_output=True,check=True).stdout,np.float32).reshape(-1,2).copy()
run('-i','film15.mp4','-frames:v',str(K),'-c','copy','-an','A.mp4')
run('-i','film15.mp4','-i','lim.mp4','-filter_complex',f"[0:v]trim=start_frame={K}:end_frame={CUT},setpts=PTS-STARTPTS[a];[1:v]trim=start_frame=48,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1[v]",'-map','[v]','-r','24','-c:v','libx264','-crf','13','-preset','slow','-pix_fmt','yuv420p','-colorspace','smpte170m','-color_primaries','bt709','-color_trc','bt709','B.mp4')
open('jl.txt','w').write("file 'A.mp4'\nfile 'B.mp4'\n")
a=aud('film15.mp4');m=np.fromfile('lim.f32',np.float32).reshape(-1,2);s0=(CUT-48)*F
o=np.zeros((s0+len(m),2),np.float32);o[:s0]=a[:s0]
g=1.;m=m*g                                    # music well above the film, without a painful jump
n=48*F;w=np.linspace(0,1,F*6)[:,None];x=m[:n].copy();x[:len(w)]=a[s0:s0+len(w)]*(1-w)+x[:len(w)]*w;o[s0:s0+n]=x;o[s0+n:]=m[n:]
o.tofile('jl.f32')
run('-f','concat','-i','jl.txt','-f','f32le','-ar','48000','-ac','2','-i','jl.f32','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart','-shortest','film16.mp4')
