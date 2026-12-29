# Edit scripts

The code behind the edit, in the order of the film. They are here to show how things were done, not as a program you can run from start to finish. The raw clips are not in this repo, some scripts expect helper files and frames in a temporary folder, and all positions are fixed for this film. `film-files/` stands for the folder that held the clips.

They use Python with OpenCV, NumPy, SciPy and Pillow, plus ffmpeg.

| Script | What it does |
|---|---|
| **part-1/** | |
| edit-one-mala.py | Paints out a second string of beads that appeared halfway through a shot |
| edit-flag-on-keychain.py | Puts the exact Tibetan flag on the keychain |
| edit-bag-drop-v2-1-layers.py, -2-animate.py, -3-join.py, -tiny-flag.py | Cuts the bag drop picture into layers, animates it, joins it to the film, and keeps a tiny flag on the bag in the next scene |
| **part-2/** | |
| edit-climax-1-eyes-and-explosion.py | Eyes and crossover: speed changes, flashes, shake |
| edit-climax-2-no-jump.py | Second version of the same scene |
| edit-climax-3-demon-and-block.py | The step-back, the demon and the block |
| edit-after-the-block.py | The shout, and white shoes painted by hand |
| **part-3/** | |
| edit-lets-go-again-and-quiet.py | Matches colors between clips so the join can't be seen |
| edit-memory-new-scores.py | The whole ink memory: closed eyes to ink, the scores, bank shots, double clutch, the mala |
| edit-bank-shots-rims.py | Recolors the rims in the bank shots |
| edit-ink-to-color-effect-uniform.py | The memory shrinks into the beads and color bursts out |
| edit-join-new-scores.py | Joins the memory to the film |
| **part-4/** | |
| edit-back-to-present-and-new-move.py | Eyes open, behind-the-back move |
| edit-join-demon-rises.py | The demon rises as he gets closer, with a heartbeat |
| edit-demon-hesi-and-to-the-rim.py | The hesi and the drive |
| edit-double-clutch-extreme.py, edit-double-clutch-extreme-music.py | The double clutch jumping between today and the memory, and its music made in code |
| edit-bold-ink-bold-effect.py, edit-paint-under-double-clutch.py | Cut paper to ink and back, and the court painted under the jump |
| edit-join-double-clutch-extreme.py | Joins it to the film |
| flash-check.py | Checks that the picture never flashes more than three times a second |
| **final/** | |
| edit-subtitles.py | Burns in the subtitles and writes the .srt file |
| looks.py, looks_y.py | Draws the title and credit lettering |
| edit-final-film.py | Puts title, credit and subtitles on the 1080p film |
| film-map-1-match.py, film-map-2-check.py | Finds which clip every film frame came from |

Fonts, not included: Londrina Solid, Noto Serif Tibetan and Nunito, all free on Google Fonts.
