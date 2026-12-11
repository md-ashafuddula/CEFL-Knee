from models.cefl_knee import DESIGNS, build_backbone

for pool in ('gap', 'gem'):
    for d in DESIGNS:
        m = build_backbone({'design': d, 'num_tasks': 3, 'pretrained': False, 'spatial_pool': pool})
        s = m.param_summary()['shared']
        print(f'{pool:3s} {d:11s} shared={s:>9,d}  {s*4/1e6:5.2f} MB per transfer')