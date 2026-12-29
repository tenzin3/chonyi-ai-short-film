# Burns the subtitles into the 1080p film. Words and times checked against the film's own sound. Frames at 24 fps, end not included.
import subprocess as sp
from PIL import Image,ImageDraw,ImageFont
L=[(313,375,"Yo, you wanna play 2-on-2?"),(396,426,"Me?"),(449,484,"Sure."),(1178,1224,"Give me that shit!"),
(1314,1364,"It's fine. Let's go again."),(1700,1752,"Go! Go! Go!"),(1919,1963,"You're so good at going inside."),(1968,2012,"Always go inside.")]
f=ImageFont.truetype('nunito.ttf',62);Y=1530
inp=[];fc=[];prev='0:v'
for i,(a,b,t) in enumerate(L):
    t=t.replace("'","\u2019")
    S=3;F=ImageFont.truetype('nunito.ttf',62*S);im=Image.new('RGBA',(1080*S,140*S),(43,27,22,0));d=ImageDraw.Draw(im)
    d.text((540*S,70*S),t,font=F,anchor='mm',fill=(255,244,220,255),stroke_width=5*S,stroke_fill=(43,27,22,255))
    print(t,f.getlength(t));im.resize((1080,140),Image.LANCZOS).save(f's{i}.png')
    inp+=['-loop','1','-framerate','24','-t','120','-i',f's{i}.png']
    fc.append(f"[{i+1}:v]scale=out_color_matrix=bt709:out_range=tv,format=yuva444p,fade=in:s={a}:n=3:alpha=1,fade=out:s={b-3}:n=3:alpha=1[t{i}]")
    fc.append(f"[{prev}][t{i}]overlay=0:{Y-70}:shortest=0:eof_action=pass:enable='between(n,{a},{b-1})'[v{i}]");prev=f'v{i}'
def tc(n):
    m=round(n*1000/24);return f'{m//3600000:02}:{m//60000%60:02}:{m//1000%60:02},{m%1000:03}'
open('film.srt','w').write('\n'.join(f'{i+1}\n{tc(a)} --> {tc(b)}\n{t}\n' for i,(a,b,t) in enumerate(L)))
sp.run(['ffmpeg','-v','error','-y','-i','f1080c.mp4']+inp+['-filter_complex',';'.join(fc),'-map',f'[{prev}]','-map','0:a','-frames:v','2867','-c:a','copy','-c:v','libx264','-preset','medium','-crf','15','-pix_fmt','yuv420p','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-color_range','tv','-movflags','+faststart','subs.mp4'],check=True)
