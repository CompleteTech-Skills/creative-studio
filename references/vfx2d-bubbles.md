# Comic speech bubbles

[`vfx2d_bubbles.py`](../scripts/vfx2d_bubbles.py) draws a speech, thought or shout bubble to lay over a picture, with text wrapped to fit and a tail pointing to the speaker. It writes an SVG and a transparent PNG of the same bubble. Use it for silent comics, storyboards, captions of a sound ("KA-BLAM!") and 2D scenes.

Only Pillow is required; NumPy is not used.

## Draw a bubble

```bash
python scripts/vfx2d_bubbles.py --text "Did you hear that?" --style speech \
  --frame 640x360 --rect 40,24,340,144 --speaker 420,250 --output work/bubble-01
```

This writes `bubble.svg`, `bubble.png` and `bubble.json`, which records the settings, the lines, the letter size and the SHA-256 of both pictures. The output must be a new folder, and it appears complete or not at all. The command prints the same record; errors go to stderr as JSON with exit code 1, or as a usage message with exit code 2.

Both pictures are as large as the frame and clear around the bubble, so they lie over the scene at 0, 0 without any offset. All positions are frame pixels, X right and Y down.

| Option | Default | Effect |
| --- | --- | --- |
| `--text` | required | Up to 500 characters. A line break starts a new line; other spacing is evened out. |
| `--frame` | required | Size of the scene, 32 to 4096 pixels per side and 2,000,000 pixels in all. |
| `--rect` | required | Left, top, right and bottom of the bubble, outline included and tail excluded. |
| `--speaker` | required | Point the tail aims at. Write a negative number as `--speaker=-40,90`. |
| `--style` | `speech` | `speech`: rounded box. `thought`: cloud with three dots as a tail. `shout`: spiky burst, also for sound effects. |
| `--font` | built-in | Local TrueType `glyf` font file. The file is read but never copied or embedded. |
| `--font-size` | largest that fits | Exact letter size, 6 to 512 pixels. Use one size for all bubbles of a scene. |
| `--outline` | 3 | Line thickness, 1 to 32 pixels. |
| `--fill`, `--ink` | `#ffffff`, `#111111` | Color inside the bubble; color of the outline and the text. |

From Python, `render_bubble(text, speaker_xy=..., bubble_rect=..., frame=..., style='speech', font=...)` returns the SVG text, the image and the record without the file hashes. `font` is optional and accepts a local file path. The record contains only its filename and SHA-256, not its path. `write_bubble` accepts the same option.

## Place the tail

Give a speaker point just beside the mouth or head to keep the tail clear of the face. The tail reaches the speaker when its outline has room in the frame.

- Near an edge or corner, the tail can end slightly inside the frame to make room for the outline. For an in-frame speaker, it stops short by at most the outline thickness, plus the radius of the last dot for a thought tail, within rounding to hundredths of a pixel.
- For a speaker outside the frame, the tail aims at the first frame edge in that direction. The same clearance applies there. `tail_tip` records the point reached by the tail's outline in both cases.
- The command reports an error when the speaker is inside the bubble or its outline, or there is too little room for the tail beyond the outline. The room is measured along the tail, so a slanted tail needs a speaker farther from the bubble. Thought tails need more space for their dots, about 40 pixels beyond the outline when it is straight and the outline is the default; the dots keep a gap from the cloud and its outline, or the command refuses.

## What the result guarantees

- **Inside the frame:** bubble, outline and tail never cross the frame edge.
- **Text inside the bubble:** if the text cannot fit, or not at the size you ask for, the command stops. It never cuts text. With a selected font, Chinese and Japanese text can wrap between characters without spaces.
- **No font needed:** the letters in the SVG are outlines, so it looks the same everywhere and loads nothing. The words are kept in its `<title>`.
- **Repeatable:** the same settings give the same files with the same Pillow build. Another build can compress the PNG differently.

## What it cannot do

- **Lettering limits.** Without `--font`, the font inside Pillow supports unaccented Latin letters, digits and common ASCII punctuation. With a chosen TrueType font, supported characters include precomposed accented Latin, Greek, Cyrillic, Chinese and Japanese. Missing characters are reported by code. If a non-space glyph covers no PNG samples at the chosen size, the command reports its code and stops; try a larger font size. Collections, CFF fonts, combining marks, right-to-left text, emoji and scripts needing shaping are refused. There is no kerning, ligature shaping or system font lookup. Python whitespace and line separators are treated as spacing. Selected lettering is limited to 200,000 outline points including repeated letters and curve subdivisions, and 8 million scanline crossings in the PNG.
- **Finding the head.** You choose both the bubble and the speaker point. It does not look at the picture or avoid covering something.
- **Joined or curved tails, or captions without a tail.** Every bubble has one tail.
- **Movement.** It draws one still bubble. For a moving speaker, draw one per frame with the same `--rect` and `--font-size`.

Look at the bubble over the real picture; a finished command says nothing about whether it covers something important.
