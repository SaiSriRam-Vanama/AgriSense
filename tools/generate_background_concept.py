from PIL import Image, ImageDraw, ImageFilter
import os
from pathlib import Path
import random

def lerp(a, b, t):
    return int(a + (b - a) * t)

def lerp_color(c1, c2, t):
    return (
        lerp(c1[0], c2[0], t),
        lerp(c1[1], c2[1], t),
        lerp(c1[2], c2[2], t),
    )

def create_vertical_multistop_gradient(size, stops):
    w, h = size
    img = Image.new('RGB', size)
    draw = ImageDraw.Draw(img)
    for y in range(h):
        t = y / (h - 1)
        # find two adjacent stops
        for i in range(len(stops) - 1):
            p0, c0 = stops[i]
            p1, c1 = stops[i + 1]
            if p0 <= t <= p1:
                local_t = (t - p0) / max(1e-6, (p1 - p0))
                color = lerp_color(c0, c1, local_t)
                break
        else:
            color = stops[-1][1]
        draw.line([(0, y), (w, y)], fill=color)
    return img

def add_diagonal_stripes(img, color=(255,255,255), alpha=18, spacing=40, thickness=2):
    w, h = img.size
    overlay = Image.new('RGBA', (w, h), (0,0,0,0))
    d = ImageDraw.Draw(overlay)
    # draw diagonal lines from left-bottom to right-top
    for x in range(-h, w, spacing):
        d.line([(x, h), (x + h, 0)], fill=color + (alpha,), width=thickness)
    return Image.alpha_composite(img.convert('RGBA'), overlay)

def add_vignette(img, strength=0.5):
    w, h = img.size
    vignette = Image.new('L', (w, h), 0)
    d = ImageDraw.Draw(vignette)
    # elliptical vignette
    margin = int(min(w, h) * 0.08)
    d.ellipse([margin, margin, w - margin, h - margin], fill=int(255 * strength))
    vignette = vignette.filter(ImageFilter.GaussianBlur(radius=int(min(w, h) * 0.08)))
    # apply as darken mask
    base = img.convert('RGBA')
    dark = Image.new('RGBA', (w, h), (0,0,0,180))
    base = Image.composite(dark, base, vignette)
    return base

def add_noise(img, amount=8):
    import numpy as np
    arr = np.array(img).astype('int16')
    noise = np.random.randint(-amount, amount+1, arr.shape, dtype='int16')
    arr = arr + noise
    arr = arr.clip(0,255).astype('uint8')
    return Image.fromarray(arr)

def generate(path: Path, size=(1920,1080)):
    # Soil -> Crop field color stops (top to bottom)
    # top haze -> crop green -> topsoil brown -> rich soil -> deep soil
    stops = [
        (0.00, (232, 245, 233)),  # #e8f5e9 light haze
        (0.20, (76, 175, 80)),    # #4caf50 crop green
        (0.55, (121, 85, 72)),    # #795548 topsoil
        (0.80, (93, 64, 55)),     # #5d4037 rich soil
        (1.00, (62, 39, 35)),     # #3e2723 deep soil
    ]
    base = create_vertical_multistop_gradient(size, stops)
    # subtle stripes
    with_stripes = add_diagonal_stripes(base, color=(255,255,255), alpha=14, spacing=64, thickness=2)
    # vignette
    with_vignette = add_vignette(with_stripes, strength=0.55)
    # mild texture
    textured = add_noise(with_vignette.convert('RGB'), amount=6)
    # slight blur to avoid Moiré
    final = textured.filter(ImageFilter.GaussianBlur(radius=0.6))

    path.parent.mkdir(parents=True, exist_ok=True)
    final.save(path, quality=92)
    return path

if __name__ == '__main__':
    project_root = Path(__file__).resolve().parents[1]
    out_path = project_root / 'data' / 'background_concept.jpg'
    p = generate(out_path)
    print(f'[SUCCESS] Generated concept background at: {p} (size={p.stat().st_size/1024:.1f} KB)')
