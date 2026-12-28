"""Supplementary Figure S.F.2: the US network on the NHDPlus flow network.

Basins and flowlines come from the USGS NLDI (api.water.usgs.gov/nldi), the same
service used to confirm every upstream-downstream pair in us_nhd_connectivity_matrix.csv;
state outlines from the PublicaMundi us-states GeoJSON. Downloads are cached in --cache.

Usage: python rerun_expts/make_us_map.py --root $PWD --cache DIR --out paper_latex_v12/us_basin.png
"""
import argparse, json, math, os, urllib.request

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('--root', default='.')
p.add_argument('--cache', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
os.makedirs(a.cache, exist_ok=True)

NLDI = 'https://api.water.usgs.gov/nldi/linked-data/nwissite/USGS-{}/{}'
STATES = 'https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json'
# one outlet per sub-network; every gauge of the network lies in one of these basins
OUTLETS = {'01076500': 'Pemigewasset River, NH', '01144000': 'White River, VT',
           '01111500': 'Branch River, RI', '01118500': 'Pawcatuck River, RI'}
MEMBERS = {'01076500': ['01075000', '01076000', '01076500'], '01144000': ['01142500', '01144000'],
           '01111500': ['01111300', '01111500'], '01118500': ['01117500', '01117800', '01118000', '01118500']}


def get(name, url):
    f = os.path.join(a.cache, name)
    if not os.path.exists(f):
        req = urllib.request.Request(url, headers={'User-Agent': 'pimf-map'})
        with urllib.request.urlopen(req, timeout=180) as r, open(f, 'wb') as o:
            o.write(r.read())
    return json.load(open(f))


def rings(geom):
    t, c = geom['type'], geom['coordinates']
    if t == 'Polygon':
        return [c[0]]
    if t == 'MultiPolygon':
        return [poly[0] for poly in c]
    if t == 'LineString':
        return [c]
    if t == 'MultiLineString':
        return c
    return []


coords = pd.read_csv(os.path.join(a.root, 'us_data/us_nhd_station_coordinates.csv'))
conn = pd.read_csv(os.path.join(a.root, 'us_data/us_nhd_connectivity_matrix.csv'), index_col=0)
vmap = dict(zip(conn.index, conn['Name of site']))
M = conn[[c for c in conn.columns if c.startswith('V')]]
recv = {vmap[v] for v in M.index if M.loc[v].sum() > 0}
links = [(vmap[u], vmap[d]) for d in M.index for u in M.columns if M.loc[d, u] == 1]
pos = {r['Name of site']: (r['Longitude (E)'], r['Latitude (N)']) for _, r in coords.iterrows()}

basins = {g: get(f'basin_{g}.json', NLDI.format(g, 'basin')) for g in OUTLETS}
flows = {g: get(f'flow_{g}.json', NLDI.format(g, 'navigation/UT/flowlines?distance=500')) for g in OUTLETS}
states = get('states.json', STATES)
NE = {'Maine', 'New Hampshire', 'Vermont', 'Massachusetts', 'Rhode Island', 'Connecticut', 'New York'}


def gauges(ax, label=False, size=40, only=None, arrows=True):
    keep = None if only is None else {'usgs_' + g for g in only}
    for u, d in links if arrows else []:
        if keep is not None and d not in keep:
            continue
        (x0, y0), (x1, y1) = pos[u], pos[d]
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='->', color='0.35', lw=0.8, shrinkA=4, shrinkB=4))
    for s, (x, y) in pos.items():
        if keep is not None and s not in keep:
            continue
        r = s in recv
        ax.scatter(x, y, s=size, marker='o' if r else '^', c='#c0392b' if r else '#1f5fa8',
                   edgecolors='k', linewidths=0.5, zorder=5)
        if label:
            ax.annotate(s.replace('usgs_', ''), (x, y), xytext=(4, 3), textcoords='offset points',
                        fontsize=6.5, zorder=6)


def scalebar(ax, km):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    lat = (y0 + y1) / 2
    dlon = km / (111.32 * math.cos(math.radians(lat)))
    bx, by = x0 + 0.06 * (x1 - x0), y0 + 0.06 * (y1 - y0)
    ax.plot([bx, bx + dlon], [by, by], 'k-', lw=2)
    ax.text(bx + dlon / 2, by + 0.025 * (y1 - y0), f'{km} km', ha='center', fontsize=7)


def aspect(ax):
    y0, y1 = ax.get_ylim()
    ax.set_aspect(1 / math.cos(math.radians((y0 + y1) / 2)))


fig = plt.figure(figsize=(11, 7.2))
ov = fig.add_axes([0.03, 0.16, 0.38, 0.80])
for f in states['features']:
    if f['properties']['name'] in NE:
        for r in rings(f['geometry']):
            xs, ys = zip(*r); ov.fill(xs, ys, fc='0.96', ec='0.45', lw=0.6)
for g in OUTLETS:
    for f in basins[g]['features']:
        for r in rings(f['geometry']):
            xs, ys = zip(*r); ov.fill(xs, ys, fc='#9ecae1', ec='#2171b5', lw=0.6, zorder=3)
gauges(ov, size=22, arrows=False)  # links are 8-31 km: unreadable at regional scale, shown in (b)-(e)
ov.set_xlim(-74.0, -69.6); ov.set_ylim(40.9, 45.4); aspect(ov); scalebar(ov, 100)
ov.set_title('(a) Study region (USGS Hydrologic Unit Region 1)', fontsize=9)
ov.tick_params(labelsize=7)

boxes = [[0.47, 0.55, 0.22, 0.39], [0.75, 0.55, 0.22, 0.39], [0.47, 0.07, 0.22, 0.39], [0.75, 0.07, 0.22, 0.39]]
for (g, name), box, tag in zip(OUTLETS.items(), boxes, 'bcde'):
    ax = fig.add_axes(box)
    for f in flows[g]['features']:
        for r in rings(f['geometry']):
            xs, ys = zip(*r); ax.plot(xs, ys, color='#4a90c2', lw=0.4, zorder=2)
    for f in basins[g]['features']:
        for r in rings(f['geometry']):
            xs, ys = zip(*r); ax.plot(xs, ys, color='#e08a00', lw=1.0, zorder=3)
    xs, ys = zip(*[pt for f in basins[g]['features'] for r in rings(f['geometry']) for pt in r])
    gauges(ax, label=True, only=MEMBERS[g])
    padx, pady = 0.08 * (max(xs) - min(xs)), 0.08 * (max(ys) - min(ys))
    ax.set_xlim(min(xs) - padx, max(xs) + padx); ax.set_ylim(min(ys) - pady, max(ys) + pady); aspect(ax)
    span = (ax.get_xlim()[1] - ax.get_xlim()[0]) * 111.32 * math.cos(math.radians(sum(ax.get_ylim()) / 2))
    scalebar(ax, 10 if span < 60 else 20)
    ax.set_title(f'({tag}) {name}', fontsize=9)
    ax.tick_params(labelsize=6.5)

h = [plt.Line2D([], [], marker='o', ls='', mfc='#c0392b', mec='k', label='Receiver'),
     plt.Line2D([], [], marker='^', ls='', mfc='#1f5fa8', mec='k', label='Contributor'),
     plt.Line2D([], [], color='0.35', label='Upstream-downstream link (NLDI)'),
     plt.Line2D([], [], color='#4a90c2', lw=0.8, label='NHDPlus flowline'),
     plt.Line2D([], [], color='#e08a00', label='Basin of the outlet gauge')]
fig.legend(handles=h, loc='lower left', bbox_to_anchor=(0.03, 0.0), ncol=2, fontsize=7.5, frameon=False)
fig.savefig(a.out, dpi=300)
print('wrote', a.out)
