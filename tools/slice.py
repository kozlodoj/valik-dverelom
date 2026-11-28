import json, sys, os
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(ROOT, 'art', 'gen')
OUT = os.path.join(ROOT, 'img')
META_PATH = os.path.join(OUT, 'meta.json')
meta = json.load(open(META_PATH)) if os.path.exists(META_PATH) else {}

def save(im, name, q=86, maxside=None):
    if maxside and max(im.size) > maxside:
        im = im.copy(); im.thumbnail((maxside, maxside), Image.LANCZOS)
    im.save(os.path.join(OUT, name + '.webp'), 'WEBP', quality=q, method=6)
    return im

def components(mask):
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32); n = 0; sizes = {}; boxes = {}
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0]: continue
        n += 1; stack = [(y0, x0)]; lab[y0, x0] = n; cnt = 0
        x1 = x2 = x0; y1 = y2 = y0
        while stack:
            y, x = stack.pop(); cnt += 1
            x1 = min(x1, x); x2 = max(x2, x); y1 = min(y1, y); y2 = max(y2, y)
            for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
                yy, xx = y+dy, x+dx
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n; stack.append((yy, xx))
        sizes[n] = cnt; boxes[n] = (x1, y1, x2+1, y2+1)
    return lab, sizes, boxes

def crop_cell(im, box, thr=90, keep_frac=0.02):
    cell = im.crop(box)
    a = np.array(cell)[:, :, 3]
    small = a[::2, ::2] > thr
    lab, sizes, boxes = components(small)
    if not sizes: return None, None
    big = max(sizes.values())
    keep = [k for k, s in sizes.items() if s >= big * keep_frac]
    x1 = min(boxes[k][0] for k in keep)*2; y1 = min(boxes[k][1] for k in keep)*2
    x2 = min(cell.width, max(boxes[k][2] for k in keep)*2+2); y2 = min(cell.height, max(boxes[k][3] for k in keep)*2+2)
    mask = np.isin(lab, keep).repeat(2, 0).repeat(2, 1)[:cell.height, :cell.width]
    arr = np.array(cell); arr[:, :, 3] = np.where(mask | (a > thr), a, 0) * (a > 12)
    return Image.fromarray(arr).crop((x1, y1, x2, y2)), (x1, y1, x2, y2)

def cells_by_components(im, cols, rows, thr=90, keep_frac=0.02):
    """Кадры листа по связным кускам: кусок уходит в ячейку, где его центр, — нога, вылезшая за сетку, не режется."""
    a = np.array(im)[:, :, 3]
    lab, sizes, boxes = components(a[::2, ::2] > thr)
    cw, ch = im.width / cols, im.height / rows
    per = {}
    for k, (x1, y1, x2, y2) in boxes.items():
        cx, cy = (x1 + x2), (y1 + y2)  # центр в полном масштабе
        cell = min(int(cy // ch), rows - 1) * cols + min(int(cx // cw), cols - 1)
        per.setdefault(cell, []).append(k)
    out = {}
    for cell, ks in per.items():
        big = max(sizes[k] for k in ks)
        keep = [k for k in ks if sizes[k] >= big * keep_frac]
        x1 = min(boxes[k][0] for k in keep)*2; y1 = min(boxes[k][1] for k in keep)*2
        x2 = min(im.width, max(boxes[k][2] for k in keep)*2+2); y2 = min(im.height, max(boxes[k][3] for k in keep)*2+2)
        mask = np.isin(lab, keep).repeat(2, 0).repeat(2, 1)[:im.height, :im.width]
        arr = np.array(im).copy(); arr[:, :, 3] = np.where(mask, a, 0) * (a > 12)
        out[cell] = Image.fromarray(arr).crop((x1, y1, x2, y2))
    return out

def grid(sheet, cols, rows, names, maxside=None, anchors=None, scale=None, by_components=False, keep_frac=0.02):
    im = Image.open(os.path.join(GEN, sheet, 'out.png')).convert('RGBA')
    cw, ch = im.width / cols, im.height / rows
    cc = cells_by_components(im, cols, rows, keep_frac=keep_frac) if by_components else None
    for i, n in enumerate(names):
        if not n: continue
        c, r = i % cols, i // cols
        sp = cc.get(i) if cc is not None else crop_cell(im, (int(c*cw), int(r*ch), int((c+1)*cw), int((r+1)*ch)))[0]
        if sp is None: print('empty', n); continue
        if scale: sp = sp.resize((round(sp.width*scale), round(sp.height*scale)), Image.LANCZOS)
        sp = save(sp, n, maxside=maxside)
        if anchors is not None:
            a = np.array(sp)[:, :, 3] > 90
            h = a.shape[0]
            band = a[int(h*0.62):int(h*0.82)]
            xs = np.nonzero(band)[1]
            ax = float(np.median(xs)) if len(xs) else sp.width/2
            rows_on = np.nonzero(a.any(1))[0]
            meta[n] = {'ax': round(ax, 1), 'ay': int(rows_on[-1]) + 1, 'h': int(rows_on[-1] - rows_on[0] + 1), 'w': sp.width}
        print(n, sp.size)

def magenta_split(arr, axis):
    m = (arr[:, :, 0] > 200) & (arr[:, :, 1] < 80) & (arr[:, :, 2] > 200)
    frac = m.mean(axis=1 - axis)
    segs, inseg, start = [], False, 0
    for i, f in enumerate(frac):
        if f < 0.5 and not inseg: inseg, start = True, i
        if f >= 0.5 and inseg: inseg = False; segs.append((start, i))
    if inseg: segs.append((start, len(frac)))
    return [s for s in segs if s[1] - s[0] > 40]

def tiles(names, size=128, inset=6, sheet='tiles'):
    im = Image.open(os.path.join(GEN, sheet, 'out.png')).convert('RGB')
    arr = np.array(im)
    rs = magenta_split(arr, 0); cs = magenta_split(arr, 1)
    k = 0
    for r in rs:
        for c in cs:
            t = im.crop((c[0]+inset, r[0]+inset, c[1]-inset, r[1]-inset)).resize((size, size), Image.LANCZOS)
            save(t, names[k], q=88); print(names[k], t.size); k += 1

def bands(names, inset=5, sheet='interiors'):
    im = Image.open(os.path.join(GEN, sheet, 'out.png')).convert('RGB')
    rs = magenta_split(np.array(im), 0)
    for n, r in zip(names, rs):
        b = im.crop((0, r[0]+inset, im.width, r[1]-inset)); save(b, n, q=80); print(n, b.size)

def whole(sheet, name, q=80, maxside=None, alpha=False):
    im = Image.open(os.path.join(GEN, sheet, 'out.png')).convert('RGBA' if alpha else 'RGB')
    if alpha:
        im, _ = crop_cell(im, (0, 0, im.width, im.height))
    im = save(im, name, q=q, maxside=maxside); print(name, im.size)

if __name__ == '__main__':
    what = sys.argv[1:] or ['world']
    if 'enemies' in what:
        grid('enemies', 3, 3, ['guard_walk1','guard_walk2','guard_daze','man_run1','man_run2','man_daze','lady_run1','lady_run2','lady_daze'], scale=0.62, anchors=True)
    if 'world' in what:
        grid('doors', 4, 2, ['door_shed','door_wood','door_apt','door_glass','door_podezd','door_metal','door_vault','door_hatch'], maxside=420)
        whole('boss', 'door_boss', q=86, maxside=720, alpha=True)
        grid('props', 4, 3, ['p_handle','p_shawarma','p_heart','p_key','p_lamp_off','p_lamp_on','p_sign','p_crate','p_boxes','p_ficus','p_desk','p_bench'], maxside=300)
        grid('enemies', 3, 3, ['guard_walk1','guard_walk2','guard_daze','man_run1','man_run2','man_daze','lady_run1','lady_run2','lady_daze'], scale=0.62, anchors=True)
        whole('logo', 'logo', q=86, maxside=1100, alpha=True)
        for b in ['bg_yard','bg_city','bg_boss']: whole(b, b, q=78)
        bands(['int_stair','int_office','int_bank'])
        tiles(['tile_ground','tile_soil','tile_brick','tile_panel','tile_glass','tile_granite','tile_crate','tile_concrete','tile_volcanic'])
    if 'valik' in what:
        grid('valik', 3, 3, ['valik_idle','valik_run1','valik_run2','valik_run3','valik_run4','valik_jump','valik_punch','valik_dash','valik_pound'], scale=0.62, anchors=True, by_components=True)
    if 'fedor' in what:
        grid('fedor', 3, 3, ['fedor_run1','fedor_run2','fedor_run3','fedor_smash','fedor_bounce','fedor_win','fedor_cry1','fedor_cry2','fedor_sit'],
             scale=0.62, anchors=True, by_components=True, keep_frac=0.002)
    if 'world2' in what:
        grid('doors2', 4, 3, ['door_auto','door_shutter','door_fitting','door_med','door_porthole','door_xray','door_class','door_container',
                              'door_cabin','door_gate','door_gym','door_fire'], maxside=420)
        for b in ['mall', 'clinic', 'school', 'factory']: whole('boss_' + b, 'door_boss_' + b, q=86, maxside=720, alpha=True)
        grid('props2', 4, 3, ['p_mannequin','p_cart','p_palm','p_chairs','p_cooler','p_coat','p_schooldesk','p_globe','p_cone','p_barrel','p_cement','p_spool'], maxside=300)
        grid('enemies2', 3, 4, ['cleaner_walk1','cleaner_walk2','cleaner_daze','granny_walk1','granny_walk2','granny_daze',
                                'teacher_walk1','teacher_walk2','teacher_daze','worker_walk1','worker_walk2','worker_daze'],
             scale=0.62, anchors=True, by_components=True, keep_frac=0.004)
        for b in ['bg_mall','bg_clinic','bg_school','bg_factory']: whole(b, b, q=78)
        bands(['int_mall','int_clinic'], sheet='interiors2a')
        bands(['int_school','int_factory'], sheet='interiors2b')
        tiles(['tile_snow','tile_plaster','tile_cladding','tile_paving','tile_school','tile_corrugated','tile_gravel','tile_hazard','tile_diamond'], sheet='tiles2')
        # асфальт под снегом: нижняя часть плитки со снегом без шапки
        im = Image.open(os.path.join(GEN, 'tiles2', 'out.png')).convert('RGB'); arr = np.array(im)
        r = magenta_split(arr, 0)[0]; c = magenta_split(arr, 1)[0]
        h = r[1] - r[0]
        t = im.crop((c[0] + 6, r[0] + int(h * 0.36), c[1] - 6, r[1] - 6)).resize((128, 128), Image.LANCZOS)
        save(t, 'tile_asphalt', q=88); print('tile_asphalt', t.size)
    json.dump(meta, open(META_PATH, 'w'), indent=1, ensure_ascii=False)
