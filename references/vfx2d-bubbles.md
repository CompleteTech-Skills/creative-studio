# Comic speech bubbles

[`vfx2d_bubbles.py`](../scripts/vfx2d_bubbles.py) draws a speech, thought or shout bubble to lay over a picture: text wrapped to fit, and a tail that ends at the speaker. It writes an SVG and a transparent PNG of the same bubble. Use it for silent comics, storyboards, captions of a sound ("KA-BLAM!") and 2D scenes.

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
| `--speaker` | required | Where the tail ends. Write a negative number as `--speaker=-40,90`. |
| `--style` | `speech` | `speech`: rounded box. `thought`: cloud with three dots as a tail. `shout`: spiky burst, also for sound effects. |
| `--font-size` | largest that fits | Exact letter size, 6 to 512 pixels. Use one size for all bubbles of a scene. |
| `--outline` | 3 | Line thickness, 1 to 32 pixels. |
| `--fill`, `--ink` | `#ffffff`, `#111111` | Color inside the bubble; color of the outline and the text. |

From Python, `render_bubble(text, speaker_xy=..., bubble_rect=..., frame=..., style='speech')` returns the SVG text, the image and the record without the file hashes.

## Place the tail

The tail stops exactly at the speaker point, so give a point just beside the mouth or head, not its center: the tail would cover the face.

- **Speaker outside the frame:** the tail points that way and stops at the edge of the frame. `tail_tip` in the record says where.
- **No room:** a speaker inside the bubble or right beside it is refused, and so is a bubble that touches the frame edge on the speaker's side. The dots of a thought need more room than a pointed tail, about 40 pixels with the default outline.

## What the result guarantees

- **Inside the frame:** bubble, outline and tail never cross the frame edge.
- **Text inside the bubble:** if the text cannot fit, or not at the size you ask for, the command stops. It never cuts text or splits a word.
- **No font needed:** the letters in the SVG are outlines, so it looks the same everywhere and loads nothing. The words are kept in its `<title>`.
- **Repeatable:** the same settings give the same files with the same Pillow build. Another build can compress the PNG differently.

## What it cannot do

- **Other alphabets, accents and emoji.** The letters come from the font inside Pillow, which has only unaccented Latin letters, digits and common punctuation. Any other character is refused by its code, for example `U+00E9`.
- **Finding the head.** You choose both the bubble and the speaker point. It does not look at the picture or avoid covering something.
- **Joined or curved tails, or captions without a tail.** Every bubble has one straight tail.
- **Movement.** It draws one still bubble. For a moving speaker, draw one per frame with the same `--rect` and `--font-size`.

Look at the bubble over the real picture; a finished command says nothing about whether it covers something important.
