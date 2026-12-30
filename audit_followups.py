"""Recount the two post-hoc sweeps and check matching and denominators offline."""
from files import ROOT
import csv,json

def run():
    e=ROOT/'evidence'
    def rows(name):
        with (e/(name+'.csv')).open() as fp:
            return list(csv.DictReader(fp))
    def summary(name):
        return json.loads((e/(name+'.json')).read_text())
    batch=rows('redraw')
    assert len(batch)==7600
    assert len({x['source'] for x in batch})==4000
    assert all(r['template_slot']!=r['query_slot'] for r in batch)
    for name,test in [('original',lambda r:r['original']=='1'),('replacement_only',lambda r:r['original']=='0'),('09_20',lambda r:int(r['query_slot'])>8),('other_01_08',lambda r:r['original']=='0' and int(r['query_slot'])<=8),('all',lambda r:True)]:
        sub=list(filter(test,batch))
        stats=summary('redraw')['groups'][name]
        assert len(sub)==stats['n']
        for k in ('ink','lite'):
            assert sum(r[k]==r['true_index0'] for r in sub)==stats[k]
    both=rows('control')
    assert len(both)==3200
    for k in ['ink','lite']:
        pairs={}
        for r in both:
            q=r['query']
            assert q!=r['true_ref'] and q.rsplit('/',1)[0]==r['true_ref'].rsplit('/',1)[0]
            pairs.setdefault(q,{})[r['gallery']]=r['true_ref']==r[k+'_ref']
        assert len(pairs)==1600
        a=summary('control')[k]
        assert sum(d['original'] for d in pairs.values())==a['original_gallery']
        assert sum(d['fresh'] for d in pairs.values())==a['fresh_gallery']
        assert sum(d['original'] and not d['fresh'] for d in pairs.values())==a['only_original']
        assert sum(d['fresh'] and not d['original'] for d in pairs.values())==a['only_fresh']
    print('Redraw and reference-switch counts verified.')

if __name__=='__main__':run()
