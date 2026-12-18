"""Local-only Common Voice preparation. Python 3.10+, ffmpeg on PATH.
Usage: python prepare_haz.py archive.tar.gz
Prints aggregate statistics only; no uploads or speaker identification.
"""
import tarfile,csv,io,sys,unicodedata,re,subprocess,collections
def norm(s):
    return ' '.join(re.sub(r'[^\w\s]', ' ', unicodedata.normalize('NFKC',s).translate(str.maketrans('يك','یک'))).split())
def main():
    with tarfile.open(sys.argv[1],'r:gz') as t:
        members=collections.defaultdict(list)
        for m in t:
            if m.isfile(): members[m.name.rsplit('/',1)[-1]].append(m)
        def table(name):
            ms=members[name]
            if len(ms)!=1: raise ValueError('Missing or ambiguous '+name)
            with t.extractfile(ms[0]) as f:
                return list(csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig'),delimiter='\t'))
        def keys(rows):
            return [{r[k] if k!='sentence' else norm(r[k]) for r in rows} for k in ('path','client_id','sentence')]
        dev,test=table('dev.tsv'),table('test.tsv')
        train=table('train.tsv')
        for a,b in ((train,dev),(train,test),(dev,test)):
            if any(x&y for x,y in zip(keys(a),keys(b))): raise ValueError('Split leakage')
        held=keys(dev+test)
        rows=[]; seen=set()
        for r in table('validated.tsv'):
            p,c,s=r['path'],r['client_id'],norm(r['sentence'])
            if not all((p,c,s)) or p in seen or any(v in h for v,h in zip((p,c,s),held)): continue
            if len(members[p])!=1: continue
            seen.add(p); rows.append(r)
        print('Candidates:',len(rows),'Distinct sentences:',len(keys(rows)[2]),'Speaker groups:',len(keys(rows)[1]))
        ok=0; seconds=0; failed=0
        for r in rows:
            with t.extractfile(members[r['path']][0]) as f: data=f.read()
            try:
                p=subprocess.run(['ffmpeg','-v','error','-i','pipe:0','-ac','1','-ar','16000','-f','s16le','pipe:1'],input=data,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=30)
                duration=len(p.stdout)/32000
                if p.returncode or not 0.3<=duration<=30: failed+=1;continue
                ok+=1;seconds+=duration
            except subprocess.TimeoutExpired: failed+=1
        print('Decoded:',ok,'Failed:',failed,'Hours:',round(seconds/3600,3))
        print('Training performed: false')
if __name__=='__main__': main()
