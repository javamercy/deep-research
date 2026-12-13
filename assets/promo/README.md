# Promo animation

A 39-second product video and a short README loop, drawn in code on an HTML canvas. This folder is separate from the Python package and needs no packages of its own.

| File | Purpose |
| --- | --- |
| `promo.js` | The animation. Wording is in `COPY` and `CAPTIONS`, colours in `THEMES`, icons in `ICONS`, timing in `T` and `I`, the README cut in `LOOP` |
| `index.html` | Preview with play, seek, ratio, cut, captions, speed, and theme controls |
| `export.mjs` | Saves a video, GIF, WebP, or still frames |
| `out/` | Exported files |

## Preview

```bash
python3 -m http.server 8000 --directory assets/promo
```

Open `http://localhost:8000`. Add `?ratio=3:4` for a ratio that is not in the list. The address bar keeps your choices. The preview does not change exports: pass the same choices to `export.mjs`.

## Export

You need Node 22 or later, Chrome, and `ffmpeg`. WebP also needs `img2webp` (Homebrew package `webp`).

```bash
# LinkedIn feed, any ratio as width:height
node assets/promo/export.mjs --ratio 4:5

# README loop
node assets/promo/export.mjs --cut loop --size 540 --fps 25 --out assets/promo/out/readme-loop.webp

# Still frames at chosen seconds
node assets/promo/export.mjs --ratio 1:1 --stills 6,11.5,33
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--ratio` | `16:9` | Any `width:height`. The layout rearranges itself instead of cropping |
| `--cut` | `full` | `full` or `loop` |
| `--theme` | `red` | `red`, `blue`, `pine`, `cobalt`, `emerald`, or `midnight` |
| `--no-captions` | off | Leaves out the text that explains each node |
| `--speed` | `1` | Playback speed; `1.25` makes the video 25% faster |
| `--size` | `1080` | Short side in pixels; use `2160` for 4K |
| `--fps` | `60` | Frames per second |
| `--quality` | `17` for MP4, `70` for WebP | MP4: lower is better. WebP: higher is better |
| `--out` | `out/` | The extension picks the format: `.mp4`, `.gif`, or `.webp` |

The text uses Helvetica Neue, which ships with macOS. Other systems fall back to another font, so export on a Mac to match the published files.
