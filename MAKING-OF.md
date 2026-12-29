# Making of

I described what I wanted, looked at every picture and clip, and said what was wrong with it. Claude turned that into prompts, ran them in Higgsfield, and did the edit in code. These are the steps in order.

## 1. Find a style that can move

The first pictures looked good but also looked like every other AI anime. I tried 19 pictures in different styles, then tested three of them on the same move, a crossover.

| Rough sketch | Flat bold shapes | Brush and ink wash |
|---|---|---|
| ![Rough sketch](images/style-1-rough-sketch.jpg) | ![Flat bold shapes](images/style-2-flat-bold-shapes.jpg) | ![Brush and ink wash](images/style-3-brush-and-ink-wash.jpg) |

Flat bold shapes won: cut-paper gouache, no outlines, dusty teal, cream, maroon and orange. It stays readable when things move fast. The ink wash came back later for the childhood memory.

[Prompts for this step](prompts/01-character-and-style-search.md)

## 2. Test the story with one cheap draft

Before the final style was chosen, the whole story went into a single 45-second draft. It wasn't good enough to use, but it showed what to fix. A ball was shot where there was no hoop, the invitation seemed to come from the wrong person, and he stood in the middle of the frame too often.

After that I stopped making the film in one go. Each scene was made on its own until it was right.

[Prompts for this step](prompts/02-first-storyboard-and-draft-video.md)

## 3. Picture first, then the clip

Every scene followed the same loop:

1. Make a still picture and fix it until I like it. A picture costs 0.75 credits, and a clip costs 1 credit per second.
2. Use that picture as the first frame of a short clip, 3 to 7 seconds long.
3. Often, give the clip a last frame too. When one clip ends on the exact picture the next one starts on, they join into one moving shot.
4. Join, watch, and write down what is wrong.

Everything was made as 480p drafts, and nothing was made in 1080p until the film was finished.

## 4. Part 1, the invitation

| | | | |
|---|---|---|---|
| ![Finding the court](images/01-finding-the-court.jpg) | ![Watching](images/02-watching.jpg) | ![The defender asks](images/03-the-defender-asks.jpg) | ![Chonyi answers](images/04-chonyi-answers.jpg) |

The first two clips didn't connect, so a 4-second bridge was made between them. It starts on the last frame of one clip and ends on a frame of the other.

The bag drop with the Tibetan flag keychain is not a generated clip. The video generator refused it, so the bag was animated by hand from the still picture. The flag comes from the correct public domain drawing, because the AI version had the details wrong.

[Prompts for this part](prompts/03-part-1-the-invitation.md)

## 5. Part 2, the block

| | | | |
|---|---|---|---|
| ![The face-off](images/06-the-face-off.jpg) | ![His eyes](images/07-his-eyes.jpg) | ![The step-back](images/09-the-step-back.jpg) | ![The demon comes](images/10-the-demon-comes.jpg) |

This is where the pace changes: very still, then very fast, then slow motion.

The block took several versions. In the one that worked, he sees a demon coming instead of a player, and at the moment of contact it tears away and there is only a man behind it. The two are never in the same frame here.

| | |
|---|---|
| ![It was only him](images/11-it-was-only-him.jpg) | ![Eyes closed](images/12-eyes-closed.jpg) |

[Prompts for this part](prompts/04-part-2-the-block.md)

## 6. Part 3, the memory

| | | |
|---|---|---|
| ![Three defenders](images/13-three-defenders.jpg) | ![The double clutch](images/14-double-clutch-memory.jpg) | ![The mala](images/15-the-mala.jpg) |

The first pictures of India looked like a children's book, so the memory moved to brush and ink wash. The present stays in cut paper. The change between the two is made by hand: his closed eyes run into ink, and at the end the memory shrinks into the mala and color bursts back out.

[Prompts for this part](prompts/05-part-3-the-memory.md)

## 7. Part 4, going inside

| | | |
|---|---|---|
| ![The drive and the demon](images/16-the-drive-and-the-demon.jpg) | ![The hesi](images/17-the-hesi.jpg) | ![The double clutch today](images/18-double-clutch-today.jpg) |

The basketball had to be real. The first hesi was a violation, because he held the ball with both hands and then dribbled again, so it was redone as one live left-hand dribble.

The double clutch was planned as the same move as in the memory, with the same pose and the same camera. That is why the film can jump back and forth between the two styles while he is in the air.

An ending where he asks "Wanna go again?" was made and dropped. The film ends on the basket.

[Prompts for this part](prompts/06-part-4-going-inside.md)

## 8. Edit, sound, and 1080p

- **Edit:** cuts, speed changes, camera shake, flashes, ink effects and small paint fixes, all in Python and ffmpeg. About 60% of the frames are straight from the clips, and about 40% were changed by hand. See the [film map](film-map.md).
- **Sound:** the voices and court sounds come from Kling. The music under the double clutch was made in code.
- **1080p:** the finished 480p film was upscaled once, in one piece, so none of the hand edits had to be redone.
- **Last:** subtitles, then the title and the credit.

## What I would tell someone starting

- **Judge pictures before you pay for video.** Most problems are already visible in the still.
- **Make short clips.** If one is bad, you only redo those few seconds.
- **Give the clip a first and a last frame** when it has to connect to something.
- **Don't fit everything in the frame.** If the picture shows the whole court, the camera stays still. Crop in, and it moves.
- **Never freeze the slow parts.** Slow motion still needs hair, cloth, dust or the camera to move.
- **Say what must not change.** "Exactly one ball", "beads on the right wrist only", "exactly three people". Even then, check hands, ball and wrists in every clip.
- **Fix small mistakes by hand.** An extra bracelet or a wrong shoe is quicker to paint out than to generate again.
