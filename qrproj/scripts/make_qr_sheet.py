"""Printable QR labels for the 12 real scenes (4 per member) + the metadata CSV template."""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from qr253.data import qr_matrix

KIT = os.path.join(os.path.dirname(__file__), '..', 'kit')
os.makedirs(KIT, exist_ok=True)
MEMBERS = ['Yun-Chen Tsai', 'Meng-Chi Tsai', 'Ting-Yu Yu']
CONDITIONS = ['clean', 'spatial', 'motion', 'lowlight', 'joint']
DEV = {'R01', 'R05', 'R09', 'R02'}     # one dev scene per member + one extra (4 dev / 8 test)

scenes = []
for i in range(12):
    sid = f'R{i + 1:02d}'
    scenes.append(dict(scene=sid, member=MEMBERS[i // 4], message=f'ECE253 real scene {sid}',
                       split='dev' if sid in DEV else 'test'))

c = canvas.Canvas(os.path.join(KIT, 'qr_labels_R01-R12.pdf'), pagesize=letter)
W, H = letter
side = 6 * cm                                  # printed size incl. quiet zone
for page in range(3):
    c.setFont('Helvetica-Bold', 14)
    c.drawString(2 * cm, H - 1.8 * cm, f'ECE 253 QR project - real scenes for {MEMBERS[page]}')
    c.setFont('Helvetica', 9)
    c.drawString(2 * cm, H - 2.4 * cm, 'Print at 100% scale (no "fit to page"). Version 2, error correction M, '
                 '4-module quiet zone. Cut on the dashed line.')
    for j in range(4):
        s = scenes[page * 4 + j]
        m = qr_matrix(s['message'])
        n = m.shape[0]
        x0 = 2.5 * cm + (j % 2) * 9 * cm
        y0 = H - 4 * cm - side - (j // 2) * 10.5 * cm
        c.setDash(3, 3); c.setLineWidth(0.4)
        c.rect(x0 - 0.5 * cm, y0 - 1.5 * cm, side + 1 * cm, side + 2 * cm)
        c.setDash()
        mod = side / n
        for r in range(n):
            for q in range(n):
                if m[r, q]:
                    c.rect(x0 + q * mod, y0 + (n - 1 - r) * mod, mod, mod, stroke=0, fill=1)
        c.setFont('Helvetica-Bold', 11)
        c.drawString(x0, y0 - 0.6 * cm, f"{s['scene']}  ({s['split']})")
        c.setFont('Helvetica', 8)
        c.drawString(x0, y0 - 1.1 * cm, f"payload: \"{s['message']}\"")
    c.showPage()
c.save()

with open(os.path.join(KIT, 'real_metadata_template.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['scene', 'split', 'member', 'message', 'condition', 'filename', 'phone_model', 'camera_app',
                'locked_settings', 'lighting_lux_or_desc', 'droplet_position', 'motion_direction', 'notes'])
    for s in scenes:
        for cond in CONDITIONS:
            w.writerow([s['scene'], s['split'], s['member'], s['message'], cond,
                        f"{s['scene']}_{cond}.jpg", '', '', '', '', '', '', ''])
print('kit written to', os.path.abspath(KIT))
