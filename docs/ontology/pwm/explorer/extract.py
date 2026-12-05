import argparse,json,re
from pathlib import Path

BASE = Path(__file__).resolve().parent
ONTOLOGY = BASE.parent
parser = argparse.ArgumentParser()
parser.add_argument("--presentation", action="store_true")
args = parser.parse_args()
from rdflib import Graph, Namespace, RDF, RDFS, OWL, URIRef, BNode
from rdflib.namespace import SKOS
from rdflib.collection import Collection
g=Graph(); g.parse(ONTOLOGY / "pwm.ttl")
PWM=Namespace("https://ahmedmuzammil.com/ontology/pwm#")
DCT=Namespace("http://purl.org/dc/terms/")
pw=lambda u:isinstance(u,URIRef) and str(u).startswith(str(PWM)) and not str(u).startswith(str(PWM)+"ref-")
loc=lambda u:str(u).split('#')[1]
nm=g.namespace_manager
BAD=re.compile(r'kognita|roadmap',re.I)
def clean(t):
  if t is None: return None
  t=str(t)
  if not args.presentation: return t
  t=re.sub(r'Kognita classification axis','Classification axis',t)
  t=re.sub(r'Roadmap control code','Control code',t)
  t=re.sub(r'Classifications recorded under roadmap item \d+\.','Classifications recorded for this record type.',t)
  t=re.sub(r'\u2014|\u2013',', ',t)
  if BAD.search(t):
    s=[x for x in re.split(r'(?<=[.;])\s+',t) if not BAD.search(x)]
    t=' '.join(s)
  return t.strip() or None
def fam(u):
  s=str(u)
  if 'edmcouncil.org/fibo' in s: return 'FIBO'
  if 'omg.org/spec/Commons' in s: return 'OMG Commons'
  if 'w3.org/ns/prov' in s: return 'W3C PROV-O'
  if 'w3id.org/dpv' in s: return 'DPV'
  return None
def curie(u):
  try: return u.n3(nm)
  except: return str(u)
REFS={}
for r in set(g.objects(None,PWM.cites)):
  k=loc(r)[4:]
  if args.presentation and k.startswith('KOG'): continue
  REFS[k]=clean(g.value(r,DCT.title) or g.value(r,RDFS.label)) or k
SHORT={'PWM-PRACTICE':'Defined locally (practitioner definition)'}
def cites(s):
  out=[]
  for b in g.objects(s,PWM.citation):
    r=g.value(b,PWM.cites); k=loc(r)[4:]
    if args.presentation and k.startswith('KOG'): continue
    l=clean(g.value(b,PWM.locator)) or ''
    out.append({'ref':k,'title':SHORT.get(k,REFS.get(k,k)),'loc':l})
  return out
def members(x):
  if isinstance(x,BNode):
    u=g.value(x,OWL.unionOf)
    if u is not None: return list(Collection(g,u))
    return []
  return [x]
classes=[c for c in g.subjects(RDF.type,OWL.Class) if pw(c) and g.value(c,PWM.inModule) is not None]
cset=set(classes)
nodes={}
for c in classes:
  sup=[s for s in g.objects(c,RDFS.subClassOf) if isinstance(s,URIRef)]
  align=[]
  for s in sup:
    if fam(s): align.append({'family':fam(s),'term':curie(s),'how':'subclass of'})
  for pred,how in ((SKOS.exactMatch,'exact match'),(SKOS.closeMatch,'close match')):
    for s in g.objects(c,pred):
      if fam(s): align.append({'family':fam(s),'term':curie(s),'how':how})
  fams=[a['family'] for a in align]
  primary=next((f for f in ['FIBO','OMG Commons','DPV','W3C PROV-O'] if f in fams),'Defined locally')
  notes=[clean(x) for x in g.objects(c,SKOS.scopeNote)]
  nodes[loc(c)]={'id':loc(c),'label':str(g.value(c,RDFS.label)),'alt':[str(a) for a in g.objects(c,SKOS.altLabel)],
   'def':clean(g.value(c,SKOS.definition)),'note':' '.join(n for n in notes if n) or None,
   'module':loc(g.value(c,PWM.inModule)),'parents':[loc(s) for s in sup if s in cset],
   'align':align,'source':primary,'cites':cites(c),'attrs':[],'rels':[]}
links=[]
def label(p): return str(g.value(p,RDFS.label) or loc(p))
for p in g.subjects(RDF.type,OWL.DatatypeProperty):
  if not pw(p): continue
  vf=g.value(p,PWM.valuesFrom)
  rng=g.value(p,RDFS.range)
  for d in [m for x in g.objects(p,RDFS.domain) for m in members(x)]:
    if loc(d) in nodes if pw(d) else False:
      nodes[loc(d)]['attrs'].append({'name':label(p),'range':curie(rng) if rng else '','def':clean(g.value(p,SKOS.definition)),'cites':cites(p)})
nobj=0
for p in g.subjects(RDF.type,OWL.ObjectProperty):
  if not pw(p): continue
  nobj+=1
  ds=[m for x in g.objects(p,RDFS.domain) for m in members(x)]
  rs=[m for x in g.objects(p,RDFS.range) for m in members(x)]
  vf=g.value(p,PWM.valuesFrom)
  for d in ds:
    if not(pw(d) and loc(d) in nodes): continue
    pc=[r for r in rs if pw(r) and loc(r) in nodes]
    if pc:
      for r in pc:
        links.append({'s':loc(d),'t':loc(r),'name':label(p),'def':clean(g.value(p,SKOS.definition))})
        nodes[loc(d)]['rels'].append({'name':label(p),'to':loc(r),'dir':'out'})
        nodes[loc(r)]['rels'].append({'name':label(p),'to':loc(d),'dir':'in'})
    else:
      # coded or external range: treat as attribute
      rr=', '.join(curie(r) for r in rs)
      if vf is not None: rr='code list: '+str(g.value(vf,RDFS.label) or g.value(vf,SKOS.prefLabel) or loc(vf))
      nodes[loc(d)]['attrs'].append({'name':label(p),'range':clean(rr) or '','def':clean(g.value(p,SKOS.definition)),'cites':cites(p)})
mods={loc(m):{'id':loc(m),'label':str(g.value(m,RDFS.label)),'order':int(g.value(m,PWM.moduleOrder))} for m in g.subjects(RDF.type,PWM.Module)}
meta={'title':'Private Wealth Management Ontology','version':str(g.value(URIRef('https://ahmedmuzammil.com/ontology/pwm'),OWL.versionInfo)),
 'classes':len(nodes),'objprops':nobj,'refs':REFS,'presentation':args.presentation}
json.dump({'meta':meta,'modules':mods,'classes':nodes,'links':links},open(BASE / 'data.json','w',encoding='utf-8'),indent=0)
from collections import Counter
print(len(nodes),'classes',len(links),'class links',nobj,'objprops')
print(Counter(n['source'] for n in nodes.values()))
print('attrs',sum(len(n['attrs']) for n in nodes.values()))
print('no-attr classes',sum(1 for n in nodes.values() if not n['attrs']))
# ---- SHACL usage: shapes say which class uses which property
SH=Namespace("http://www.w3.org/ns/shacl#")
s=Graph(); s.parse(ONTOLOGY / "pwm-shapes.ttl")
have={(l['s'],l['t'],l['name']) for l in links}
attrnames={k:{a['name'] for a in v['attrs']} for k,v in nodes.items()}
added=0; adda=0
for shp in s.subjects(SH.targetClass,None):
  for C in s.objects(shp,SH.targetClass):
    if not(pw(C) and loc(C) in nodes): continue
    for ps in s.objects(shp,SH.property):
      p=s.value(ps,SH.path)
      if not pw(p): continue
      tgt=s.value(ps,SH['class'])
      cands=[tgt] if tgt is not None else [m for x in g.objects(p,RDFS.range) for m in members(x)]
      isobj=(p,RDF.type,OWL.ObjectProperty) in g
      pc=[r for r in cands if r is not None and pw(r) and loc(r) in nodes]
      if isobj and pc:
        for r in pc:
          k=(loc(C),loc(r),label(p))
          if k in have: continue
          have.add(k); added+=1
          links.append({'s':k[0],'t':k[1],'name':k[2],'def':clean(g.value(p,SKOS.definition)),'shape':True})
          nodes[k[0]]['rels'].append({'name':k[2],'to':k[1],'dir':'out'})
          nodes[k[1]]['rels'].append({'name':k[2],'to':k[0],'dir':'in'})
      elif label(p) not in attrnames[loc(C)] and (g.value(p,RDFS.label) is not None):
        attrnames[loc(C)].add(label(p)); adda+=1
        rng=g.value(p,RDFS.range); vf=g.value(p,PWM.valuesFrom)
        rr='code list: '+str(g.value(vf,RDFS.label) or g.value(vf,SKOS.prefLabel) or loc(vf)) if vf is not None else (curie(rng) if rng else '')
        nodes[loc(C)]['attrs'].append({'name':label(p),'range':clean(rr) or '','def':clean(g.value(p,SKOS.definition)),'cites':cites(p)})
print('shape links',added,'shape attrs',adda)
json.dump({'meta':meta,'modules':mods,'classes':nodes,'links':links},open(BASE / 'data.json','w',encoding='utf-8'),indent=0)
print('total links',len(links),'no-attr classes',sum(1 for n in nodes.values() if not n['attrs']),'isolated',sum(1 for n in nodes.values() if not n['rels']))
# ---- worked example: which classes actually carry which properties
e=Graph(); e.parse(ONTOLOGY / "examples" / "pwm-example.ttl")
typ={}
for i,c in e.subject_objects(RDF.type):
  if pw(c) and loc(c) in nodes: typ.setdefault(i,set()).add(loc(c))
ea=el=0
for i,cs in typ.items():
  for p,o in e.predicate_objects(i):
    if not pw(p) or p==RDF.type or g.value(p,RDFS.label) is None: continue
    for C in cs:
      if (p,RDF.type,OWL.ObjectProperty) in g and o in typ:
        for r in typ[o]:
          k=(C,r,label(p))
          if k in have: continue
          have.add(k); el+=1
          links.append({'s':C,'t':r,'name':k[2],'def':clean(g.value(p,SKOS.definition)),'example':True})
          nodes[C]['rels'].append({'name':k[2],'to':r,'dir':'out'})
          nodes[r]['rels'].append({'name':k[2],'to':C,'dir':'in'})
      elif label(p) not in attrnames[C] and not ((p,RDF.type,OWL.ObjectProperty) in g and any(pw(x) and loc(x) in nodes for x in g.objects(p,RDFS.range))):
        attrnames[C].add(label(p)); ea+=1
        rng=g.value(p,RDFS.range); vf=g.value(p,PWM.valuesFrom)
        rr='code list: '+str(g.value(vf,RDFS.label) or g.value(vf,SKOS.prefLabel) or loc(vf)) if vf is not None else (curie(rng) if rng else '')
        nodes[C]['attrs'].append({'name':label(p),'range':clean(rr) or '','def':clean(g.value(p,SKOS.definition)),'cites':cites(p)})
print('example links',el,'example attrs',ea)
# property-level source index: which attributes cite which reference
idx={}
for n in nodes.values():
  for a in n['attrs']:
    for c in a['cites']:
      idx.setdefault(c['ref'],{}).setdefault(a['name'],set()).add(n['id'])
  for c in n['cites']:
    idx.setdefault(c['ref'],{}).setdefault('__class__',set()).add(n['id'])
meta['sourceIndex']={k:{a:sorted(v) for a,v in d.items()} for k,d in idx.items()}
json.dump({'meta':meta,'modules':mods,'classes':nodes,'links':links},open(BASE / 'data.json','w',encoding='utf-8'),separators=(',',':'))
print('total links',len(links),'no-attr',sum(1 for n in nodes.values() if not n['attrs']),'isolated',sum(1 for n in nodes.values() if not n['rels']))
for k in ['Client','Account','Position']: print(k,[a['name'] for a in nodes[k]['attrs']],[(r['name'],r['to']) for r in nodes[k]['rels']])
