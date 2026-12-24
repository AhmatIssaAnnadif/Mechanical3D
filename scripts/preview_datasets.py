"""Local, read-only dataset gallery for Mechanical3D. Place in scripts/ or project root."""
import base64
import html
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if ROOT.name == 'scripts':
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image


def esc(x):
    return html.escape(str(x))


def arr(t):
    return t.detach().cpu().numpy() if hasattr(t, 'detach') else np.asarray(t)


def imgtag(a, title, desc=''):
    a = np.asarray(a, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format='PNG')
    uri = base64.b64encode(buf.getvalue()).decode('ascii')
    return (f'<figure><img alt="{esc(title)}" src="data:image/png;base64,{uri}">'
            f'<figcaption><b>{esc(title)}</b><br>{esc(desc)}</figcaption></figure>')


def mask_img(a):
    return np.asarray(a, dtype=np.uint8) * 255


def pseudo_image(depth, mask):
    depth = arr(depth).squeeze()
    valid = arr(mask).squeeze().astype(bool) & np.isfinite(depth) & (depth > 0)
    rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if not valid.any():
        return rgb, 'Gecerli piksel yok'
    lo, hi = float(depth[valid].min()), float(depth[valid].max())
    # Blue = near, yellow = far. Invalid = black. No cross-scene normalization.
    q = np.clip((depth[valid] - lo) / max(hi - lo, 1e-12), 0, 1)
    stops = np.array([[33, 72, 155], [22, 164, 148], [250, 221, 67]])
    rgb[valid] = np.stack([np.interp(q, [0, .5, 1], stops[:, i]) for i in range(3)], 1).astype(np.uint8)
    return rgb, f'Mavi: yakin | Sari: uzak | Siyah: gecersiz | {lo:.4g} - {hi:.4g} (kamera birimi)'


def sample_card(s, label):
    ims = arr(s['images'])
    frames = arr(s['frame_numbers'])
    depths = arr(s['depth_values'])
    k = arr(s['intrinsics'])[0]
    fg = arr(s['foreground'])[0, 0]
    sup = arr(s['image_support'])[0, 0]
    figs = []
    for j, name in enumerate(['Referans goruntu', 'Kaynak goruntu 1', 'Kaynak goruntu 2']):
        rgb = np.rint(np.clip(ims[j].transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
        figs.append(imgtag(rgb, name, f'Kare / gorunum: {int(frames[j])}'))
    figs.append(imgtag(mask_img(fg), 'On plan / ROI', 'Yaklasik maske veya ROI; kesin sinir degil'))
    figs.append(imgtag(mask_img(sup), 'Goruntu destegi', 'Beyaz: gercek goruntu alani; siyah: gecersiz'))
    if 'depth_ref_pseudo' in s:
        rgb, legend = pseudo_image(s['depth_ref_pseudo'], s['valid_mask'])
        figs.append(imgtag(rgb, 'uCO3D pseudo-derinlik', legend))
        if 'supervision_weight' in s:
            w = arr(s['supervision_weight']).squeeze()
            figs.append(imgtag(np.rint(np.clip(w, 0, 1)*255).astype(np.uint8), 'Egitim agirligi', 'Siyah: 0 | Gri: 0.5 | Beyaz: 1'))
    modes = s.get('foreground_modes', '')
    return (f'<section><h2>{esc(label)}</h2><p class="meta">Kategori: {esc(s["category"])} | '
            f'Sekans / sahne: {esc(s["sequence_id"])} | {esc(modes)}</p>'
            f'<div class="grid">{"".join(figs)}</div><p class="meta">'
            f'Boyut: {ims.shape[-1]} x {ims.shape[-2]} | {len(depths)} derinlik hipotezi | '
            f'Near: {depths[0]:.5g} | Far: {depths[-1]:.5g} | '
            f'Referans K: fx={k[0,0]:.3f}, fy={k[1,1]:.3f}, cx={k[0,2]:.3f}, cy={k[1,2]:.3f}'
            f'</p></section>')


def page(cards):
    return '''<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>Mechanical3D | Veri setleri</title>
<style>body{font:16px system-ui,sans-serif;background:#f2f5f7;color:#172b3b;margin:0}main{max-width:1280px;margin:auto;padding:30px}h1{font-size:30px;margin-bottom:6px}h2{font-size:21px;margin:0 0 10px}p{line-height:1.5}.meta{font-size:14px;color:#486070;overflow-wrap:anywhere}section{background:white;padding:22px;border:1px solid #d4dde3;border-radius:10px;margin:18px 0}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}figure{margin:0}img{width:100%;display:block;background:#101820;border-radius:4px;image-rendering:auto}figcaption{font-size:13px;padding:7px 0;line-height:1.4} @media(max-width:700px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}</style></head><body><main>
<h1>Mechanical3D - Veri Hazirlama</h1><p>Gercek veri setlerinden hazirlanmis MVS ornekleri. uCO3D: 4218 triplet (3372 egitim, 449 dogrulama, 397 test). Skoltech3D: 2000 triplet, 20 sahne; bagimsiz degerlendirme icin ayrildi.</p>
<p>Bu galeri model tahmini degildir. uCO3D pseudo-derinlikleri fiziksel olcum degildir. Skoltech3D referans derinlikleri ve test hedefleri bu betik tarafindan okunmaz.</p>''' + ''.join(cards) + '</main></body></html>'


def main():
    if Path.cwd().resolve() != ROOT:
        raise SystemExit('Run from the Mechanical3D project root.')
    import mechanical_mvs_dataset_v2 as u
    import skoltech3d_mvs_dataset as s
    cards = []
    rows = u.read_indices('extended_all')
    for origin in ('base', 'debug'):
        r = next(r for r in rows['train'] if r['origin'] == origin)
        ds = u.MechanicalMVSDataset('train', [r], val_targets=True)
        try:
            print('Loading uCO3D', origin, flush=True)
            cards.append(sample_card(ds[0], 'uCO3D - Train ' + origin.title()))
        finally:
            ds.close()
    ix = s.InputIndex()
    for scene in ('steel_grater', 'vintage_camera'):
        i = next(i for i, r in enumerate(ix.rows) if r['scene'] == scene)
        print('Loading Skoltech3D', scene, flush=True)
        cards.append(sample_card(s.Skoltech3DDataset(ix, [i])[0], 'Skoltech3D - ' + scene))
    dest = ROOT / 'outputs' / 'dataset_demo' / 'dataset_gallery.html'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(page(cards), encoding='utf-8')
    print('GALLERY:', dest)


if __name__ == '__main__':
    main()
