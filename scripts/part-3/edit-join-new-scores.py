# new memory (frames 1316 to 2126) goes into film17; the rest is copied untouched
import numpy as np,subprocess,os
os.chdir('/tmp/p');A,Z,N=1316,2127,2666;NEW=os.path.getsize('vv.raw')//(480*848*3);D=NEW-(Z-A);print('film grows by',D)
run=lambda c:subprocess.run(c,shell=True,check=True)
E="-c:v libx264 -crf 13 -preset slow -pix_fmt yuv420p -colorspace smpte170m -color_primaries bt709 -color_trc bt709"
run(f"ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s 480x848 -r 24 -i vv.raw {E} segv.mp4")
run(f"ffmpeg -v error -y -i film17.mp4 -frames:v {A} -an -c copy v_a.mp4")
run(f"ffmpeg -v error -y -ss {Z/24+.001:.4f} -i film17.mp4 -an -c copy -avoid_negative_ts make_zero v_c.mp4")
open('jv.txt','w').write(f"file 'v_a.mp4'\nduration {A/24:.6f}\nfile 'segv.mp4'\nduration {NEW/24:.6f}\nfile 'v_c.mp4'\n")
f=np.frombuffer(subprocess.run('ffmpeg -v error -i film17.mp4 -ac 2 -ar 48000 -f f32le -',shell=True,capture_output=True).stdout,np.float32).reshape(-1,2)[:N*2000]
s=np.fromfile('sv.f32',np.float32).reshape(-1,2);k=1200;w=np.linspace(0,1,k)[:,None];a,z,y=A*2000,Z*2000,(Z+D)*2000
m=s[a:y].copy();m[:k]=f[a:a+k]*(1-w)+m[:k]*w;m[-k:]=m[-k:]*(1-w)+f[z-k:z]*w
o=np.concatenate([f[:a],m,f[z:]]);o.tofile('jv.f32');print('peak',np.abs(o).max(),len(o)/2000)
run("ffmpeg -v error -y -f concat -safe 0 -i jv.txt -f f32le -ar 48000 -ac 2 -i jv.f32 -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -movflags +faststart film18.mp4")
open('D','w').write(str(D))
